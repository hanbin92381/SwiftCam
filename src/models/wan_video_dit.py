import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from diffsynth.models.utils import hash_state_dict_keys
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
    # Use PyTorch SDPA on CPU and when no optional CUDA backend is installed.
    accelerated = FLASH_ATTN_3_AVAILABLE or FLASH_ATTN_2_AVAILABLE or SAGE_ATTN_AVAILABLE
    if compatibility_mode or not q.is_cuda or not accelerated:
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
    else:  # SageAttention
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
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

def rope_apply(x, freqs, num_heads, phase=None):
    if freqs is None and phase is None:
        return x
    # RoPE 应用于 Q/K：
    # 1) 将最后一维按复数对重排；2) 与预计算的复指数频率相乘；3) 再还原为实数张量。
    # 这样做等价于在不同位置施加“相位旋转”，从而编码时空位置信息。
    # 1. reshape the real tensor x to (..., n, d)
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)

    if phase is not None:
        phase = rearrange(phase, "b s (n d) -> b s n d", n=num_heads)
        pad_dim = x.shape[-1] // 2 - phase.shape[-1]
        if pad_dim < 0:
            raise ValueError(f"RoPE phase has too many dims: phase={phase.shape[-1]}, complex_head={x.shape[-1] // 2}")
        phase = F.pad(phase, (pad_dim, 0), value=0.0)
        phase_shift = torch.exp(1j * phase)
        freqs = phase_shift if freqs is None else freqs.unsqueeze(0) * phase_shift

    # 2. convert the real tensor x to a complex tensor
    #    (..., d) to (..., d/2, 2) and treat it as a complex tensor
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))

    # 3. multiply the complex tensors to apply the rotation
    #    here freqs is exactly freqs_cis
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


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
        control_camera_dit_input,
        t_mod, freqs,
        size_frame, size_height, size_width, # that of latents
        ):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)

        # SwiftCam adds frame-wise target/source interaction before Wan self-attention.
        if hasattr(self, 'frame_wise_attn'):
            input_x = modulate(self.norm1(x), shift_msa, scale_msa)
            input_x = rearrange(input_x, '(two b) (f h w) d -> two b f h w d', two=2, f=size_frame, h=size_height, w=size_width)     # trg || src
            size_batch = input_x.shape[1]

            camera_signal = None if control_camera_dit_input is None else control_camera_dit_input.get("cam_emb")
            if hasattr(self, "cam_encoder"):
                if camera_signal is None:
                    raise ValueError("This DiT block has cam_encoder, but control_camera_dit_input['cam_emb'] is missing.")
                camera_signal = camera_signal.to(dtype=x.dtype, device=x.device)
                expected_shape = (size_batch, 2, size_frame, 16)
                if tuple(camera_signal.shape) != expected_shape:
                    raise ValueError(f"cam_encoder input must be {expected_shape}, got {tuple(camera_signal.shape)}")
                cam_emb = self.cam_encoder(camera_signal)
                input_x[0, ...] = input_x[0, ...] + cam_emb[:, 0, :, None, None, :]
                input_x[1, ...] = input_x[1, ...] + cam_emb[:, 1, :, None, None, :]
            freqs_2b, freqs_2f = freqs
            input_x = rearrange(input_x, 'two b f h w d -> b two f h w d')
            frame_wise_attn_output = self.frame_wise_attn(
                input_x,
                freqs_2f,
                control_camera_dit_input=control_camera_dit_input,
            )
            frame_wise_attn_output = rearrange(frame_wise_attn_output, 'b two f h w d -> (b f) (two h w) d')

            x = rearrange(x, '(two b) (f h w) d -> two b f h w d', two=2, f=size_frame, h=size_height, w=size_width)
            x = rearrange(x, 'two b f h w d -> (b f) (two h w) d')
            x = x + gate_msa * frame_wise_attn_output
            x = rearrange(x, '(b f) (two h w) d -> (two b) (f h w) d', two=2, f=size_frame, h=size_height, w=size_width)

            input_x = modulate(self.norm1(x), shift_msa, scale_msa)
            x = x + gate_msa * self.self_attn(input_x, freqs_2b)

        else:
            input_x = modulate(self.norm1(x), shift_msa, scale_msa)
            self_attn_freqs = freqs[0] if isinstance(freqs, tuple) else freqs
            x = x + gate_msa * self.self_attn(input_x, self_attn_freqs)
        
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

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None):
        # x: [B_patch, C_in, F_latent, H_latent, W_latent].
        x = self.patch_embedding(x)
        # x: [B_patch, D, F_token, H_token, W_token].
        camera_phase_tokens = None
        if getattr(self, "control_adapter", None) is not None:
            if control_camera_latents_input is None:
                raise ValueError("dit.control_adapter requires control_camera_latents_input")
            # control_camera_latents_input: [B, 2, C_cam, F_token, H_image, W_image].
            control_camera = rearrange(control_camera_latents_input, "b two c f h w -> (two b) c f h w")
            control_camera = control_camera.to(dtype=x.dtype, device=x.device)
            # camera_tokens: [(2*B), D, F_token, H_token, W_token], matching patch tokens.
            camera_tokens = self.control_adapter(control_camera)
            if camera_tokens.shape != x.shape:
                raise ValueError(f"control_adapter output shape {tuple(camera_tokens.shape)} does not match patch tokens {tuple(x.shape)}")
            if getattr(self, "control_adapter_add_tokens", True):
                x = x + camera_tokens
            if getattr(self, "control_adapter_return_tokens", False):
                # camera_phase_tokens: [B, 2, F_token, H_token, W_token, D].
                camera_phase_tokens = rearrange(camera_tokens, "(two b) d f h w -> b two f h w d", two=2).contiguous()
        grid_size = x.shape[2:]
        # x: [B_patch, F_token * H_token * W_token, D].
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        return x, grid_size, camera_phase_tokens  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    
    def forward(self,
            x: torch.Tensor,
            timestep: torch.Tensor,

            context: torch.Tensor,
            control_camera_dit_input: Optional[dict] = None,
            control_camera_latents_input: Optional[torch.Tensor] = None,
            clip_feature: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            use_reentrant_checkpointing: bool = False,
            **kwargs,
            ):
        # Encode conditions, patchify latents, run DiT blocks, and reconstruct latents.
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        
        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)
        
        x, (f, h, w), camera_phase_tokens = self.patchify(x, control_camera_latents_input)
        if camera_phase_tokens is not None:
            control_camera_dit_input = {} if control_camera_dit_input is None else dict(control_camera_dit_input)
            control_camera_dit_input["phase_emb"] = camera_phase_tokens
        if self.training and use_gradient_checkpointing and use_reentrant_checkpointing and not x.requires_grad:
            # Reentrant checkpointing requires at least one grad-carrying input.
            # ZeRO-3 needs this path because non-reentrant checkpointing can see
            # partitioned zero-sized parameters during backward recomputation.
            x.requires_grad_(True)
        
        # Frame-wise attention uses a two-branch spatial RoPE table.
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
                            control_camera_dit_input,
                            t_mod, freqs,
                            f, h, w,
                            use_reentrant=use_reentrant_checkpointing,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context,                         
                        control_camera_dit_input,
                        t_mod, freqs,                        
                        f, h, w, 
                        use_reentrant=use_reentrant_checkpointing,

                    )
            else:
                x = block(x, context,                             
                            control_camera_dit_input,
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
        else:
            config = {}
        return state_dict, config
