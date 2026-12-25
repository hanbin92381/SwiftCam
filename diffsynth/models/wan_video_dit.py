import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from .utils import hash_state_dict_keys

try:
    from thirdparty.prope.torch import PropeDotProductAttention
except ModuleNotFoundError:
    PropeDotProductAttention = None

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    
    
def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    # 注意：这里统一封装了多种注意力后端（FlashAttn3/2、SageAttention、PyTorch SDPA）。
    # 目标是“优先快实现、失败时自动降级”，并统一输入输出形状为 [B, S, C]。
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)

def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    # divide the dimension (dim) into frame (f), height (h), and width (w)
    # calculate the RoPE values for the frame (f) dimension
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta) # torch.Size([end, (dim - 2 * (dim // 3)) // 2])

    # calculate the RoPE values for the height (h) dimension
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta) # torch.Size([end, (dim // 3) // 2])

    # calculate the RoPE values for the width (w) dimension
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta) # torch.Size([end, (dim // 3) // 2])

    # all values in these tensors are complex numbers, and exist on the unit circle in the complex plane.
    # 이것을 풀어 설명하면 다음과 같습니다.`
    # the magnitude of each value is always 1.
    # the range of the real part (cos) is [-1, 1].
    # the range of the imaginary part (sin) is [-1, 1].
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # | theta value     | rotation frequency | rotation period (wavelength) | feature |    
    # | large (e.g., 10000) | low (slow rotation) | long             | useful for long-range dependency (standard) |
    # | small (e.g., 500) | high (fast rotation) | short            | useful for local dependency |    

    # 1d rope precompute
    # 1. calculate the rotation frequency to use in RoPE. the formula is 1 / (theta^(2k/dim))
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
    # 2. outer product of each position (0~end-1) and frequency to create a matrix of shape (end, dim/2)
    #    this is the actual rotation angle (m * θ) at each position
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    # 3. convert the rotation angle to a complex number using the Euler formula (e^(i * mθ) = cos(mθ) + i*sin(mθ))
    #    this complex number is multiplied by the query/key vector later to perform the rotation
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64 # create a complex number with magnitude r and angle theta
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    # RoPE 应用于 Q/K：
    # 1) 将最后一维按复数对重排；2) 与预计算的复指数频率相乘；3) 再还原为实数张量。
    # 这样做等价于在不同位置施加“相位旋转”，从而编码时空位置信息。
    # 1. reshape the real tensor x to (..., n, d)
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)

    # 2. convert the real tensor x to a complex tensor
    #    (..., d) to (..., d/2, 2) and treat it as a complex tensor
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))

    # 3. multiply the complex tensors to apply the rotation
    #    here freqs is exactly freqs_cis
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


def custom_meshgrid(*args):
    return torch.meshgrid(*args, indexing="ij")


def ray_condition(K, c2w, height, width, device):
    # K: [B, F, 4] = fx, fy, cx, cy in pixel units. c2w: [B, F, 4, 4].
    batch = K.shape[0]
    dtype = c2w.dtype
    j, i = custom_meshgrid(
        torch.linspace(0, height - 1, height, device=device, dtype=dtype),
        torch.linspace(0, width - 1, width, device=device, dtype=dtype),
    )
    i = i.reshape(1, 1, height * width).expand(batch, 1, height * width) + 0.5
    j = j.reshape(1, 1, height * width).expand(batch, 1, height * width) + 0.5

    fx, fy, cx, cy = K.chunk(4, dim=-1)
    zs = torch.ones_like(i)
    xs = (i - cx) / fx.clamp(min=1e-6) * zs
    ys = (j - cy) / fy.clamp(min=1e-6) * zs
    directions = torch.stack((xs, ys, zs.expand_as(ys)), dim=-1)
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    rays_d = directions @ c2w[..., :3, :3].transpose(-1, -2)
    rays_o = c2w[..., :3, 3]
    rays_o = rays_o[:, :, None].expand_as(rays_d)
    rays_dxo = torch.linalg.cross(rays_o, rays_d, dim=-1)
    plucker = torch.cat([rays_dxo, rays_d], dim=-1)
    return plucker.reshape(batch, c2w.shape[1], height, width, 6)


def build_latent_plucker_input(intrinsic, c2w, height, width):
    batch, frames = c2w.shape[:2]
    K = intrinsic.unsqueeze(1).expand(batch, frames, 4).to(device=c2w.device, dtype=c2w.dtype)
    plucker = ray_condition(K, c2w, height, width, device=c2w.device)
    plucker = plucker.permute(0, 1, 4, 2, 3).contiguous()
    plucker = plucker.unsqueeze(3).expand(batch, frames, 6, 4, height, width)
    return plucker.reshape(batch, frames, 24, height, width).transpose(1, 2).contiguous()


def build_pixel_plucker_input(intrinsic, c2w, height, width):
    # Pack full pixel-frame cameras into Wan's causal 4-frame latent groups:
    # latent0 <- [frame0, frame0, frame0, frame0], latent1 <- [1,2,3,4], ...
    batch, frames = c2w.shape[:2]
    K = intrinsic.unsqueeze(1).expand(batch, frames, 4).to(device=c2w.device, dtype=c2w.dtype)
    plucker = ray_condition(K, c2w, height, width, device=c2w.device)
    plucker = plucker.permute(0, 4, 1, 2, 3).contiguous()
    plucker = torch.cat(
        [plucker[:, :, 0:1].repeat_interleave(4, dim=2), plucker[:, :, 1:]],
        dim=2,
    )
    batch, channels, packed_frames, height, width = plucker.shape
    return (
        plucker.transpose(1, 2)
        .contiguous()
        .view(batch, packed_frames // 4, 4, channels, height, width)
        .transpose(2, 3)
        .contiguous()
        .view(batch, packed_frames // 4, channels * 4, height, width)
        .transpose(1, 2)
        .contiguous()
    )


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class SimpleAdapter(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size, stride, downscale_factor=8, num_residual_blocks=1):
        super().__init__()
        self.downscale_factor = downscale_factor
        self.pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=downscale_factor)
        self.conv = nn.Conv2d(
            in_dim * downscale_factor * downscale_factor,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(out_dim) for _ in range(num_residual_blocks)]
        )

    def forward(self, x):
        batch, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(batch * frames, channels, height, width)
        x = self.pixel_unshuffle(x)
        x = self.conv(x)
        x = self.residual_blocks(x)
        x = x.view(batch, frames, x.shape[1], x.shape[2], x.shape[3])
        return x.permute(0, 2, 1, 3, 4)


class LightweightPluckerAdapter(nn.Module):
    def __init__(self, out_dim, hidden_dim=128):
        super().__init__()
        self.proj_in = nn.Conv2d(24, hidden_dim, kernel_size=1)
        self.act = nn.SiLU()
        self.spatial = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.proj_out = nn.Conv2d(hidden_dim, out_dim, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x, output_size):
        batch, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(batch * frames, channels, height, width)
        x = F.adaptive_avg_pool2d(x, output_size)
        x = self.proj_out(self.act(self.spatial(self.act(self.proj_in(x)))))
        x = x.view(batch, frames, x.shape[1], x.shape[2], x.shape[3])
        return x.permute(0, 2, 1, 3, 4).contiguous()


class PluckerTokenAdapter(nn.Module):
    def __init__(self, dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class LoRALinear(nn.Module):
    """
    manual LoRA implementation for nn.Linear layer.
    freeze the weights of the original layer, and only train LoRA matrices A, B.
    """
    def __init__(self, original_layer: nn.Linear, rank: int, alpha: int):
        super().__init__()
        self.original_layer = original_layer
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        
        # initialize LoRA matrices
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
        self.scale = alpha / rank
        
        # freeze the weights of the original layer
        self.original_layer.requires_grad_(False)

    def forward(self, x):
        # add the output of the original layer and the output of the LoRA layer
        original_output = self.original_layer(x)
        lora_output = self.lora_B(self.lora_A(x)) * self.scale
        return original_output + lora_output

# Deprecated historical pair-attention prototype. SwiftCam runtime uses the
# configured FrameWiseSpatialAttention module instead.
class DeprecatedPairAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, rank: int = 0, alpha: int = 16):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim) # 1536, 1536
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

        self.rank = rank

        if rank > 0:
            self.q_lora = LoRALinear(self.q, rank, alpha)
            self.k_lora = LoRALinear(self.k, rank, alpha)
            self.v_lora = LoRALinear(self.v, rank, alpha)

            self.norm_q_lora = RMSNorm(dim, eps=eps)
            self.norm_k_lora = RMSNorm(dim, eps=eps)            

        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs):
        # x: (b_half f) n h w d   where n is 3 for triplet (trg, src, init) or 2 for pair (trg, src)
        # n is inferred from x.shape[1]; einops 不指定 n 的大小让 rearrange 自适应
        batch_size, n_blocks, height, width, dim = x.shape

        x_trg = x[:, 0:1, ...]
        x_src = x[:, 1:, ...]

        # source
        if self.rank > 0:
            q_src = self.norm_q_lora(self.q_lora(x_src))
            k_src = self.norm_k_lora(self.k_lora(x_src))
            v_src = self.v_lora(x_src)
        else:
            q_src = self.norm_q(self.q(x_src))
            k_src = self.norm_k(self.k(x_src))
            v_src = self.v(x_src)

        # target
        q = self.norm_q(self.q(x_trg))
        k = self.norm_k(self.k(x_trg))
        v = self.v(x_trg)

        # reunion
        q = torch.cat([q, q_src], dim=1)
        q = rearrange(q, 'fb n h w d -> fb (n h w) d')  # b, s, d

        k = torch.cat([k, k_src], dim=1)
        k = rearrange(k, 'fb n h w d -> fb (n h w) d')  # b, s, d

        v = torch.cat([v, v_src], dim=1)
        v = rearrange(v, 'fb n h w d -> fb (n h w) d')  # b, s, d

        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)


class FrameWiseSpatialAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        pair_attn_type: str = "self",
        pair_rope_mode: str = "rope",
        prope_image_height: Optional[int] = None,
        prope_image_width: Optional[int] = None,
    ):
        """Frame-local target/source attention with selectable pair positional encoding."""
        super().__init__()
        if pair_attn_type not in ("self", "cross", "target_self_cross"):
            raise ValueError("pair_attn_type must be 'self', 'cross', or 'target_self_cross'")
        if pair_rope_mode not in ("rope", "prope"):
            raise ValueError("pair_rope_mode must be 'rope' or 'prope'")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if pair_rope_mode == "prope" and self.head_dim % 4 != 0:
            raise ValueError("PRoPE requires per-head dimension to be divisible by 4")
        self.pair_attn_type = pair_attn_type
        self.pair_rope_mode = pair_rope_mode
        self.prope_image_height = prope_image_height
        self.prope_image_width = prope_image_width
        self.prope_attn_cache = {}

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(self.num_heads)

    def _get_prope_attn(self, patches_x, patches_y, cameras, device, dtype, cache_role="self"):
        """Return a cached PRoPE module for this token grid and camera count."""
        if PropeDotProductAttention is None:
            raise ModuleNotFoundError("pair_rope_mode='prope' requires thirdparty/prope/torch.py")
        if self.prope_image_height is None or self.prope_image_width is None:
            raise ValueError("PRoPE requires prope_image_height and prope_image_width")
        key = f"{cache_role}_{cameras}cam_{patches_y}x{patches_x}_{self.prope_image_height}x{self.prope_image_width}"
        if key not in self.prope_attn_cache:
            self.prope_attn_cache[key] = PropeDotProductAttention(
                head_dim=self.head_dim,
                patches_x=patches_x,
                patches_y=patches_y,
                image_width=self.prope_image_width,
                image_height=self.prope_image_height,
            )
        return self.prope_attn_cache[key].to(device=device, dtype=dtype)

    def _build_prope_camera_inputs(self, cam_intrinsic, cam_extrinsic, dtype, device):
        """Convert SwiftCam camera tensors into PRoPE view matrices and intrinsics."""
        if cam_intrinsic is None or cam_extrinsic is None:
            raise ValueError("pair_rope_mode='prope' requires cam_intrinsic and cam_extrinsic")
        intrinsic_cond, intrinsic_trg = cam_intrinsic
        intrinsic_cond = intrinsic_cond.to(device=device, dtype=dtype)
        intrinsic_trg = intrinsic_trg.to(device=device, dtype=dtype)
        cam_extrinsic = cam_extrinsic.to(device=device, dtype=dtype)

        batch_size, frame_size, pose_dim = cam_extrinsic.shape
        if pose_dim != 12:
            raise ValueError(f"cam_extrinsic must be [B, F, 12], got {tuple(cam_extrinsic.shape)}")

        target_c2w = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4).repeat(batch_size, frame_size, 1, 1)
        target_c2w[:, :, :3, :] = cam_extrinsic.reshape(batch_size, frame_size, 3, 4)
        source_c2w = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4).repeat(batch_size, frame_size, 1, 1)

        # PRoPE expects camera<-world view matrices. The pair order matches x[:, 0/1] = target/source.
        c2w_pair = torch.stack([target_c2w, source_c2w], dim=1)
        viewmats = self._invert_se3(c2w_pair)

        k_trg = self._intrinsic_to_k(intrinsic_trg)
        k_cond = self._intrinsic_to_k(intrinsic_cond)
        ks = torch.stack([k_trg, k_cond], dim=1).unsqueeze(2).expand(batch_size, 2, frame_size, 3, 3).contiguous()

        viewmats = rearrange(viewmats, "b two f h w -> (b f) two h w")
        ks = rearrange(ks, "b two f h w -> (b f) two h w")
        expected = batch_size * frame_size
        if viewmats.shape != (expected, 2, 4, 4) or ks.shape != (expected, 2, 3, 3):
            raise ValueError("Invalid PRoPE camera tensor shape after flattening batch/frame")
        return viewmats, ks

    def _intrinsic_to_k(self, intrinsic):
        """Expand [fx, fy, cx, cy] intrinsics to a 3x3 K matrix."""
        batch_size = intrinsic.shape[0]
        k = torch.zeros(batch_size, 3, 3, device=intrinsic.device, dtype=intrinsic.dtype)
        k[:, 0, 0] = intrinsic[:, 0]
        k[:, 1, 1] = intrinsic[:, 1]
        k[:, 0, 2] = intrinsic[:, 2]
        k[:, 1, 2] = intrinsic[:, 3]
        k[:, 2, 2] = 1
        return k

    def _invert_se3(self, transforms):
        """Invert homogeneous camera transforms with SE(3) structure."""
        rot_inv = transforms[..., :3, :3].transpose(-1, -2)
        trans = transforms[..., :3, 3]
        out = torch.zeros_like(transforms)
        out[..., :3, :3] = rot_inv
        out[..., :3, 3] = -torch.einsum("...ij,...j->...i", rot_inv, trans)
        out[..., 3, 3] = 1
        return out

    def _split_heads(self, x):
        """Convert [B, S, D] to [B, heads, S, head_dim]."""
        return rearrange(x, "b s (n d) -> b n s d", n=self.num_heads)

    def _merge_heads(self, x):
        """Convert [B, heads, S, head_dim] back to [B, S, D]."""
        return rearrange(x, "b n s d -> b s (n d)")

    def _prope_self_attention(self, q, k, v, viewmats, ks, height, width):
        """Apply PRoPE self-attention over one or more camera branches."""
        cameras = viewmats.shape[1]
        attn = self._get_prope_attn(width, height, cameras, q.device, q.dtype, cache_role="self")
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)
        x = attn(q, k, v, viewmats=viewmats.to(dtype=q.dtype), Ks=ks.to(dtype=q.dtype))
        return self._merge_heads(x)

    def _prope_cross_attention(self, q, k, v, q_viewmats, q_ks, kv_viewmats, kv_ks, height, width):
        """Apply PRoPE cross-attention with separate query/output and key/value cameras."""
        q_attn = self._get_prope_attn(width, height, q_viewmats.shape[1], q.device, q.dtype, cache_role="q")
        kv_attn = self._get_prope_attn(width, height, kv_viewmats.shape[1], q.device, q.dtype, cache_role="kv")

        q_attn._precompute_and_cache_apply_fns(q_viewmats.to(dtype=q.dtype), q_ks.to(dtype=q.dtype))
        kv_attn._precompute_and_cache_apply_fns(kv_viewmats.to(dtype=q.dtype), kv_ks.to(dtype=q.dtype))

        q = q_attn._apply_to_q(self._split_heads(q))
        k = kv_attn._apply_to_kv(self._split_heads(k))
        v = kv_attn._apply_to_kv(self._split_heads(v))
        x = F.scaled_dot_product_attention(q, k, v)
        x = q_attn._apply_to_o(x)
        return self._merge_heads(x)

    def forward(self, x, freqs, cam_intrinsic=None, cam_extrinsic=None):
        """Run pair attention for target/source tokens in each compressed frame."""
        # x: [B, 2, F, H, W, D]，2 分别是 target/source。
        batch_size, two, frame_size, height, width, dim = x.shape
        if two != 2:
            raise ValueError(f"FrameWiseSpatialAttention expects two branches, got {two}.")
        if self.pair_rope_mode == "prope":
            if cam_extrinsic is None or tuple(cam_extrinsic.shape[:2]) != (batch_size, frame_size):
                got = None if cam_extrinsic is None else tuple(cam_extrinsic.shape)
                raise ValueError(f"PRoPE expects cam_extrinsic [B={batch_size}, F={frame_size}, 12], got {got}")
            viewmats, ks = self._build_prope_camera_inputs(
                cam_intrinsic,  # ([B, 4], [B, 4])
                cam_extrinsic,  # [B, F, 12]
                dtype=x.dtype,
                device=x.device,
            )  # viewmats: [B*F, 2, 4, 4], ks: [B*F, 2, 3, 3] 其中 2 是 0-target和1-source/cond

        if self.pair_attn_type == "self":
            # SwiftCam: concatenate target/source spatial tokens within each frame for bidirectional attention.
            x = rearrange(x, "b two f h w d -> (b f) (two h w) d", two=2)
            q = self.norm_q(self.q(x))
            k = self.norm_k(self.k(x))
            v = self.v(x)
            if self.pair_rope_mode == "prope":
                x = self._prope_self_attention(q, k, v, viewmats, ks, height, width)
            else:
                q = rope_apply(q, freqs, self.num_heads)
                k = rope_apply(k, freqs, self.num_heads)
                x = self.attn(q, k, v)
            x = self.o(x)
            return rearrange(
                x,
                "(b f) (two h w) d -> b two f h w d",
                b=batch_size,
                f=frame_size,
                two=2,
                h=height,
                w=width,
            )

        # cross 模式：target query attend source key/value，只更新 target，source 输出置零。
        x_trg = rearrange(x[:, 0], "b f h w d -> (b f) (h w) d")
        x_src = rearrange(x[:, 1], "b f h w d -> (b f) (h w) d")
        q = self.norm_q(self.q(x_trg))

        spatial_len = height * width

        if self.pair_attn_type == "cross":
            # 纯 source 条件：target 只从 source/cond 读取信息，最接近后续 source K/V cache 的目标。
            k = self.norm_k(self.k(x_src))
            v = self.v(x_src)
            if self.pair_rope_mode == "prope":
                x_trg = self._prope_cross_attention(
                    q,
                    k,
                    v,
                    viewmats[:, 0:1],
                    ks[:, 0:1],
                    viewmats[:, 1:2],
                    ks[:, 1:2],
                    height,
                    width,
                )
            else:
                q = rope_apply(q, freqs[:spatial_len], self.num_heads)
                k = rope_apply(k, freqs[spatial_len:2 * spatial_len], self.num_heads)
                x_trg = self.attn(q, k, v)
        else:
            # target_self_cross：target 从 [target, source] 一起读取；
            # 比纯 cross 更接近原始 self-attn-pre，但 source 本身仍不被更新。
            kv = torch.cat([x_trg, x_src], dim=1)
            k = self.norm_k(self.k(kv))
            v = self.v(kv)
            if self.pair_rope_mode == "prope":
                x_trg = self._prope_cross_attention(
                    q,
                    k,
                    v,
                    viewmats[:, 0:1],
                    ks[:, 0:1],
                    viewmats,
                    ks,
                    height,
                    width,
                )
            else:
                q = rope_apply(q, freqs[:spatial_len], self.num_heads)
                k = rope_apply(k, freqs, self.num_heads)
                x_trg = self.attn(q, k, v)

        x_trg = self.o(x_trg)
        x_trg = rearrange(x_trg, "(b f) (h w) d -> b f h w d", b=batch_size, f=frame_size, h=height, w=width)
        x_src = torch.zeros_like(x_trg)
        return torch.stack([x_trg, x_src], dim=1)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y

        # x: (b_half f) (three h w) d


        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(self, x, context,         
        cam_intrinsic, # [batch, 4]
        cam_extrinsic, # [batch, compressed_frames, 12]        
        cam_plucker,
        cam_plucker_shared,
        t_mod, freqs,        
        size_frame, size_height, size_width, # that of latents
        #no_src_intrinsic=False,        
        ):
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)

        # SwiftCam range: this branch exists only when frame-wise camera attention is configured.
        if hasattr(self, 'frame_wise_attn') and getattr(self, 'use_swiftcam_camera_branch', True):
            shift_msa0, scale_msa0, gate_msa0, shift_mlp0, scale_mlp0, gate_mlp0 = (
                self.modulation0.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)

            input_x = modulate(self.norm0(x), shift_msa0, scale_msa0)
            input_x = rearrange(input_x, '(two b) (f h w) d -> two b f h w d', two=2, f=size_frame, h=size_height, w=size_width)     # trg || src
            size_batch = input_x.shape[1]

            camera_injection = getattr(self, 'camera_injection', 'mlp')
            if camera_injection == 'mlp':
                # ===== SwiftCam camera-conditioning branch =====
                # 在原 Wan DiT 上注入相机控制信息：
                # - cam_extrinsic: 每帧 3x4(扁平12维) 外参
                # - cam_intrinsic: (cond, trg) 两个内参
                intrinsic_cond, intrinsic_trg = cam_intrinsic
                # 下面只为 16D MLP camera encoder 构造归一化后的局部副本。
                # 这里不是 in-place 修改；Plucker/PRoPE 仍使用原始 cam_intrinsic。
                intrinsic_trg = intrinsic_trg/(intrinsic_trg[:, 2:3]*2)
                intrinsic_cond = intrinsic_cond/(intrinsic_cond[:, 2:3]*2)

                # krt: 使用目标外参（R|t）编码目标分支几何（trg 分支恒用）
                cam_emb_krt = self.cam_encoder(torch.cat([intrinsic_trg.unsqueeze(1).repeat(1, size_frame, 1), cam_extrinsic], dim=-1))

                # extrinsic_It: 旋转置 I，仅保留平移；同时是 extrinsic_I0 的中间量
                extrinsic_It = cam_extrinsic.clone()
                extrinsic_It[:, :, 0] = 1
                extrinsic_It[:, :, 1] = 0
                extrinsic_It[:, :, 2] = 0
                extrinsic_It[:, :, 4] = 0
                extrinsic_It[:, :, 5] = 1
                extrinsic_It[:, :, 6] = 0
                extrinsic_It[:, :, 8] = 0
                extrinsic_It[:, :, 9] = 0
                extrinsic_It[:, :, 10] = 1

                # kI0: 在 It 基础上把平移清零，src 分支恒用
                extrinsic_I0 = extrinsic_It.clone()
                extrinsic_I0[:, :, 3] = 0
                extrinsic_I0[:, :, 7] = 0
                extrinsic_I0[:, :, 11] = 0
                cam_emb_kI0 = self.cam_encoder(torch.cat([intrinsic_cond.unsqueeze(1).repeat(1, size_frame, 1), extrinsic_I0], dim=-1))
                input_x[0:1, ...] = input_x[0:1, ...] + cam_emb_krt.unsqueeze(0).unsqueeze(3).unsqueeze(4)
                input_x[1:2, ...] = input_x[1:2, ...] + cam_emb_kI0.unsqueeze(0).unsqueeze(3).unsqueeze(4)
            elif camera_injection == 'plucker_block':
                if cam_plucker is None:
                    raise ValueError("camera_injection='plucker_block' requires cam_plucker")
                plucker_trg = cam_plucker[:, 0].to(dtype=x.dtype, device=x.device)
                plucker_src = cam_plucker[:, 1].to(dtype=x.dtype, device=x.device)
                cam_emb_krt_spatial = self.cam_plucker_adapter(plucker_trg, (size_height, size_width)).permute(0, 2, 3, 4, 1).contiguous()
                cam_emb_kI0_spatial = self.cam_plucker_adapter(plucker_src, (size_height, size_width)).permute(0, 2, 3, 4, 1).contiguous()
                input_x[0, ...] = input_x[0, ...] + cam_emb_krt_spatial
                input_x[1, ...] = input_x[1, ...] + cam_emb_kI0_spatial
            elif camera_injection == 'plucker_shared':
                if cam_plucker_shared is None:
                    raise ValueError("camera_injection='plucker_shared' requires cam_plucker_shared")
                shared_trg = cam_plucker_shared[:, 0].permute(0, 2, 3, 4, 1).contiguous()
                shared_src = cam_plucker_shared[:, 1].permute(0, 2, 3, 4, 1).contiguous()
                cam_emb_krt_spatial = self.cam_plucker_adapter(shared_trg)
                cam_emb_kI0_spatial = self.cam_plucker_adapter(shared_src)
                input_x[0, ...] = input_x[0, ...] + cam_emb_krt_spatial
                input_x[1, ...] = input_x[1, ...] + cam_emb_kI0_spatial
            elif camera_injection == 'none':
                # No additive camera-control embedding; camera tensors can still drive PRoPE below.
                pass
            else:
                raise ValueError(f"Unknown camera_injection: {camera_injection}")

            freqs_2b, freqs_2f = freqs
            input_x = rearrange(input_x, 'two b f h w d -> b two f h w d')
            frame_wise_attn_output = self.frame_wise_attn(
                input_x,
                freqs_2f,
                cam_intrinsic=cam_intrinsic,
                cam_extrinsic=cam_extrinsic,
            )
            frame_wise_attn_output = rearrange(frame_wise_attn_output, 'b two f h w d -> (b f) (two h w) d')

            x = rearrange(x, '(two b) (f h w) d -> two b f h w d', two=2, f=size_frame, h=size_height, w=size_width)
            x = rearrange(x, 'two b f h w d -> (b f) (two h w) d')

            if gate_msa0.shape[0] == 2 * size_batch:
                # 当 target/source 使用不同 timestep 调制时，gate_msa0 是 [2B, 1, D]；
                # Frame-wise output is [B*F, 2HW, D], so expand the gate to the same layout.
                gate_msa0_pair = rearrange(gate_msa0, '(two b) one d -> b two one d', two=2, b=size_batch)
                gate_msa0_pair = gate_msa0_pair[:, None].expand(
                    size_batch,
                    size_frame,
                    2,
                    size_height * size_width,
                    self.dim,
                )
                gate_msa0_pair = rearrange(gate_msa0_pair, 'b f two hw d -> (b f) (two hw) d')
            else:
                # 旧行为 timestep.shape=[1] 时仍走广播。
                gate_msa0_pair = gate_msa0

            x = x + gate_msa0_pair * frame_wise_attn_output

            # prepare to return to self attn input (batch -> frame, pair -> batch)
            x = rearrange(x, '(b f) (two h w) d -> (two b) (f h w) d', two=2, f=size_frame, h=size_height, w=size_width)

            input_x = modulate(self.norm1(x), shift_msa, scale_msa)
            x = x + gate_msa * self.self_attn(input_x, freqs_2b)

        else:
            input_x = modulate(self.norm1(x), shift_msa, scale_msa)
            x = x + gate_msa * self.self_attn(input_x, freqs)
        
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.ffn(input_x)
        return x

class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x):
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if t_mod.ndim == 2:
            t_mod = t_mod.unsqueeze(1)
        shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
        x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


class WanModel(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
    ):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim)  # clip_feature_dim = 1280

    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        grid_size = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        return x, grid_size  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    
    def forward(self,
            x: torch.Tensor,
            timestep: torch.Tensor,

            cam_intrinsic: torch.Tensor,
            cam_extrinsic: torch.Tensor,
            context: torch.Tensor,
            cam_plucker: Optional[torch.Tensor] = None,
            clip_feature: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            **kwargs,
            ):
        # ===== Wan/SwiftCam main forward =====
        # 1) 时间/文本条件编码
        # 2) patchify 到 token 序列
        # 3) 构造原始视频分支和 target/source pair 分支的 RoPE 频率
        # 4) 逐层 DiT block（可选梯度检查点）
        # 5) head + unpatchify 还原视频 latent
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)
        
        x, (f, h, w) = self.patchify(x)
        cam_plucker_shared = None
        if getattr(self, "camera_injection", "mlp") == "plucker_shared":
            if cam_plucker is None:
                raise ValueError("camera_injection='plucker_shared' requires cam_plucker")
            b, two, c, pf, ph, pw = cam_plucker.shape
            shared = self.shared_plucker_encoder(
                cam_plucker.reshape(b * two, c, pf, ph, pw).to(dtype=x.dtype, device=x.device)
            )
            cam_plucker_shared = shared.reshape(b, two, self.dim, shared.shape[2], shared.shape[3], shared.shape[4])
        
        # SwiftCam frame-wise attention uses paired target/source spatial tokens.
        freqs_2f = torch.cat([
            self.freqs[0][:2].view(2, 1, 1, -1).expand(2, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(2, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(2, h, w, -1)
        ], dim=-1).reshape(2 * h * w, 1, -1).to(x.device)

        freqs_2b = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward

        for i, block in enumerate(self.blocks):
            freqs = (freqs_2b, freqs_2f)
            
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x, context,                             
                            cam_intrinsic, 
                            cam_extrinsic,
                            cam_plucker,
                            cam_plucker_shared,
                            t_mod, freqs,                            
                            f, h, w, 
                            use_reentrant=False,                            
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context,                         
                        cam_intrinsic, 
                        cam_extrinsic,
                        cam_plucker,
                        cam_plucker_shared,
                        t_mod, freqs,                        
                        f, h, w, 
                        use_reentrant=False,

                    )
            else:
                x = block(x, context,                             
                            cam_intrinsic, 
                            cam_extrinsic,
                            cam_plucker,
                            cam_plucker_shared,
                            t_mod, freqs,                          
                            f, h, w, 
                          )

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x

    @staticmethod
    def state_dict_converter():
        return WanModelStateDictConverter()
    
    
class WanModelStateDictConverter:
    def __init__(self):
        pass

    def from_diffusers(self, state_dict):
        rename_dict = {
            "blocks.0.attn1.norm_k.weight": "blocks.0.self_attn.norm_k.weight",
            "blocks.0.attn1.norm_q.weight": "blocks.0.self_attn.norm_q.weight",
            "blocks.0.attn1.to_k.bias": "blocks.0.self_attn.k.bias",
            "blocks.0.attn1.to_k.weight": "blocks.0.self_attn.k.weight",
            "blocks.0.attn1.to_out.0.bias": "blocks.0.self_attn.o.bias",
            "blocks.0.attn1.to_out.0.weight": "blocks.0.self_attn.o.weight",
            "blocks.0.attn1.to_q.bias": "blocks.0.self_attn.q.bias",
            "blocks.0.attn1.to_q.weight": "blocks.0.self_attn.q.weight",
            "blocks.0.attn1.to_v.bias": "blocks.0.self_attn.v.bias",
            "blocks.0.attn1.to_v.weight": "blocks.0.self_attn.v.weight",
            "blocks.0.attn2.norm_k.weight": "blocks.0.cross_attn.norm_k.weight",
            "blocks.0.attn2.norm_q.weight": "blocks.0.cross_attn.norm_q.weight",
            "blocks.0.attn2.to_k.bias": "blocks.0.cross_attn.k.bias",
            "blocks.0.attn2.to_k.weight": "blocks.0.cross_attn.k.weight",
            "blocks.0.attn2.to_out.0.bias": "blocks.0.cross_attn.o.bias",
            "blocks.0.attn2.to_out.0.weight": "blocks.0.cross_attn.o.weight",
            "blocks.0.attn2.to_q.bias": "blocks.0.cross_attn.q.bias",
            "blocks.0.attn2.to_q.weight": "blocks.0.cross_attn.q.weight",
            "blocks.0.attn2.to_v.bias": "blocks.0.cross_attn.v.bias",
            "blocks.0.attn2.to_v.weight": "blocks.0.cross_attn.v.weight",
            "blocks.0.ffn.net.0.proj.bias": "blocks.0.ffn.0.bias",
            "blocks.0.ffn.net.0.proj.weight": "blocks.0.ffn.0.weight",
            "blocks.0.ffn.net.2.bias": "blocks.0.ffn.2.bias",
            "blocks.0.ffn.net.2.weight": "blocks.0.ffn.2.weight",
            "blocks.0.norm2.bias": "blocks.0.norm3.bias",
            "blocks.0.norm2.weight": "blocks.0.norm3.weight",
            "blocks.0.scale_shift_table": "blocks.0.modulation",
            "condition_embedder.text_embedder.linear_1.bias": "text_embedding.0.bias",
            "condition_embedder.text_embedder.linear_1.weight": "text_embedding.0.weight",
            "condition_embedder.text_embedder.linear_2.bias": "text_embedding.2.bias",
            "condition_embedder.text_embedder.linear_2.weight": "text_embedding.2.weight",
            "condition_embedder.time_embedder.linear_1.bias": "time_embedding.0.bias",
            "condition_embedder.time_embedder.linear_1.weight": "time_embedding.0.weight",
            "condition_embedder.time_embedder.linear_2.bias": "time_embedding.2.bias",
            "condition_embedder.time_embedder.linear_2.weight": "time_embedding.2.weight",
            "condition_embedder.time_proj.bias": "time_projection.1.bias",
            "condition_embedder.time_proj.weight": "time_projection.1.weight",
            "patch_embedding.bias": "patch_embedding.bias",
            "patch_embedding.weight": "patch_embedding.weight",
            "scale_shift_table": "head.modulation",
            "proj_out.bias": "head.head.bias",
            "proj_out.weight": "head.head.weight",
        }
        state_dict_ = {}
        for name, param in state_dict.items():
            if name in rename_dict:
                state_dict_[rename_dict[name]] = param
            else:
                name_ = ".".join(name.split(".")[:1] + ["0"] + name.split(".")[2:])
                if name_ in rename_dict:
                    name_ = rename_dict[name_]
                    name_ = ".".join(name_.split(".")[:1] + [name.split(".")[1]] + name_.split(".")[2:])
                    state_dict_[name_] = param
        if hash_state_dict_keys(state_dict) == "cb104773c6c2cb6df4f9529ad5c60d0b":
            config = {
                "model_type": "t2v",
                "patch_size": (1, 2, 2),
                "text_len": 512,
                "in_dim": 16,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "window_size": (-1, -1),
                "qk_norm": True,
                "cross_attn_norm": True,
                "eps": 1e-6,
            }
        else:
            config = {}
        return state_dict_, config
    
    def from_civitai(self, state_dict):
        if hash_state_dict_keys(state_dict) == "9269f8db9040a9d860eaca435be61814":
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 16,
                "dim": 1536,
                "ffn_dim": 8960,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 12,
                "num_layers": 30,
                "eps": 1e-6
            }
        elif hash_state_dict_keys(state_dict) == "aafcfd9672c3a2456dc46e1cb6e52c70":
            config = {
                "has_image_input": False,
                "patch_size": [1, 2, 2],
                "in_dim": 16,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6
            }
        elif hash_state_dict_keys(state_dict) == "6bfcfb3b342cb286ce886889d519a77e":
            config = {
                "has_image_input": True,
                "patch_size": [1, 2, 2],
                "in_dim": 36,
                "dim": 5120,
                "ffn_dim": 13824,
                "freq_dim": 256,
                "text_dim": 4096,
                "out_dim": 16,
                "num_heads": 40,
                "num_layers": 40,
                "eps": 1e-6
            }
        # Wan2.2 5B conversion was removed; SwiftCam supports Wan2.1 1.3B/14B only.
        else:
            config = {}
        return state_dict, config
