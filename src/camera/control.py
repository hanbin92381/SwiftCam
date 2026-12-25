"""Camera representation builders, adapter layers, and DiT patching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch
import torch.nn as nn
from einops import rearrange

from .geometry import (
    build_patch_projection_mats,
    build_pixel_plucker_input,
    build_token_ray_directions,
    build_rerope_projection_mats,
    invert_se3,
    world_to_ray_mats,
)
from .fbank_rope import apply_fbank_4x4, mask_fbank_pairs, scatter_fbank_phase, select_low_fbank_pairs
from .prope_torch import _prepare_apply_fns, _rope_precompute_coeffs, prope_dot_product_attention
from ..models.wan_video_dit import AttentionModule, RMSNorm, rope_apply


CameraInjection = Literal["none", "pose_mlp", "control_adapter"]
CameraReferenceMode = Literal["per_frame", "source_first_frame"]
RopeType = Literal[
    "default",
    "prope",
    "relray",
    "redirector_phase",
    "fbank_relray",
    "fbank_rerope",
    "fbank_redirector",
    "fbank_patch_prope",
]
SUPPORTED_ROPE_TYPES = (
    "default",
    "prope",
    "relray",
    "redirector_phase",
    "fbank_relray",
    "fbank_rerope",
    "fbank_redirector",
    "fbank_patch_prope",
)
REDIRECTOR_ROPE_TYPES = ("redirector_phase", "fbank_redirector")
FBANK_MATRIX_ROPE_TYPES = ("fbank_relray", "fbank_rerope", "fbank_patch_prope")
FBANK_ROPE_TYPES = (*FBANK_MATRIX_ROPE_TYPES, "fbank_redirector")


# -----------------------------------------------------------------------------
# Experiment configuration
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraControlConfig:
    """Camera-control experiment switches used by training and inference."""

    camera_injection: CameraInjection = "pose_mlp"
    rope_type: RopeType = "default"
    camera_reference_mode: CameraReferenceMode = "per_frame"
    plucker_downscale_factor: int = 8
    control_adapter_init_path: Optional[str] = None
    # Add adapter features to visual tokens independently of phase conditioning.
    control_adapter_add_tokens: bool = True
    fbank_pairs: int = 16
    fbank_apply_vo: bool = False

    def __post_init__(self) -> None:
        if self.camera_injection not in ("none", "pose_mlp", "control_adapter"):
            raise ValueError("camera_injection must be 'none', 'pose_mlp', or 'control_adapter'")
        if self.rope_type not in SUPPORTED_ROPE_TYPES:
            raise ValueError(f"rope_type must be one of {SUPPORTED_ROPE_TYPES}")
        if self.camera_reference_mode not in ("per_frame", "source_first_frame"):
            raise ValueError(f"camera_reference_mode must be 'per_frame' or 'source_first_frame'")
        if self.camera_reference_mode != "per_frame" and self.rope_type != "fbank_patch_prope":
            raise ValueError("source_first_frame camera reference is only supported by fbank_patch_prope")
        if self.rope_type in REDIRECTOR_ROPE_TYPES and self.camera_injection != "control_adapter":
            raise ValueError(f"rope_type={self.rope_type!r} requires camera_injection='control_adapter'")
        if self.fbank_pairs <= 0:
            raise ValueError("fbank_pairs must be positive")
        if self.rope_type in FBANK_MATRIX_ROPE_TYPES and (2 * self.fbank_pairs) % 4:
            raise ValueError("fbank_pairs must select real channels divisible by 4")

def camera_control_signature(config: CameraControlConfig, *, include_inactive: bool = False) -> dict[str, Any]:
    """Compare only active settings on load. Save all switches for older readers."""
    signature = {"camera_injection": config.camera_injection, "rope_type": config.rope_type}
    if include_inactive or config.rope_type == "fbank_patch_prope":
        signature["camera_reference_mode"] = config.camera_reference_mode
    if include_inactive or config.camera_injection == "control_adapter":
        signature["plucker_downscale_factor"] = config.plucker_downscale_factor
        signature["control_adapter_add_tokens"] = config.control_adapter_add_tokens
    if include_inactive or config.rope_type in FBANK_ROPE_TYPES:
        signature["fbank_pairs"] = config.fbank_pairs
        signature["fbank_apply_vo"] = config.fbank_apply_vo
    return signature


# -----------------------------------------------------------------------------
# Pair attention and camera adapter layers
# -----------------------------------------------------------------------------


class FrameWiseAttention(nn.Module):
    """Pair spatial attention over target/source branches."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        eps: float = 1e-6,
        rope_type: str = "default",
        fbank_pairs: int = 16,
        fbank_apply_vo: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.rope_type = rope_type
        self.fbank_pairs = fbank_pairs
        self.fbank_apply_vo = fbank_apply_vo

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(num_heads)
        self.use_phase_vo = False

        if rope_type == "redirector_phase":
            # ReDirector-style phase shifts only the spatial RoPE pairs; branch/frame
            # pairs are padded with zero phase inside rope_apply().
            phase_dim_per_head = self.head_dim // 3
            self.use_phase_vo = True
        elif rope_type == "fbank_redirector":
            phase_dim_per_head = self.fbank_pairs
            self.use_phase_vo = self.fbank_apply_vo
        else:
            phase_dim_per_head = None

        if phase_dim_per_head is not None:
            self.rope_phase_qk = nn.Sequential(
                nn.SiLU(),
                nn.Linear(dim, num_heads * phase_dim_per_head, bias=False),
            )
            nn.init.zeros_(self.rope_phase_qk[-1].weight)
            if self.use_phase_vo:
                self.rope_phase_vo = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(dim, num_heads * phase_dim_per_head, bias=False),
                )
                nn.init.zeros_(self.rope_phase_vo[-1].weight)

    def _prepare_fbank_matrices(
        self,
        control_camera_dit_input: Optional[dict[str, Any]],
        batch_size: int,
        frame_size: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Prepare fbank 4x4 matrices in the same token layout used by attention.

        Input token grid:
            x layout before flatten: [B, 2, F_token, H_token, W_token, D]
        Output:
            q/k/out matrices: [(B*F_token), (2*H_token*W_token), 4, 4]
            or (None, None, None) for non-matrix fbank methods.
        """
        if self.rope_type == "fbank_relray":
            if control_camera_dit_input is None or "fbank_raymats" not in control_camera_dit_input:
                raise ValueError("fbank_relray requires control_camera_dit_input['fbank_raymats']")
            # Keep SE(3) inverse construction in fp32 even when training runs in fp16/bf16.
            raymats = control_camera_dit_input["fbank_raymats"].to(device=device, dtype=torch.float32)
            # raymats: [B, 2, F_token, H_token, W_token, 4, 4].
            expected = (batch_size, 2, frame_size, height, width, 4, 4)
            if tuple(raymats.shape) != expected:
                raise ValueError(f"fbank_raymats must be {expected}, got {tuple(raymats.shape)}")
            # Flatten frame into batch and target/source spatial tokens into sequence.
            raymats = rearrange(raymats, "b two f h w i j -> (b f) (two h w) i j")
            # For PRoPE-style transforms: Q uses P^T, K/V use P^-1, O uses P.
            return raymats.transpose(-1, -2), invert_se3(raymats), raymats

        if self.rope_type == "fbank_rerope":
            if control_camera_dit_input is None \
                or "fbank_rerope_qmats" not in control_camera_dit_input \
                or "fbank_rerope_kmats" not in control_camera_dit_input:
                raise ValueError("fbank_rerope requires control_camera_dit_input['fbank_rerope_qmats'] and ['fbank_rerope_kmats']")
            q_mats = control_camera_dit_input["fbank_rerope_qmats"].to(device=device)
            k_mats = control_camera_dit_input["fbank_rerope_kmats"].to(device=device)
            # q_mats/k_mats are camera-level: [B, 2, F_token, 4, 4].
            expected = (batch_size, 2, frame_size, 4, 4)
            if tuple(q_mats.shape) != expected or tuple(k_mats.shape) != expected:
                raise ValueError(
                    f"fbank_rerope matrices must be {expected}, "
                    f"got q={tuple(q_mats.shape)}, k={tuple(k_mats.shape)}"
                )
            # q_mats is P^T, so output inverse of the K/V transform is P.
            out_mats = q_mats.transpose(-1, -2)
            # Broadcast camera-level matrices to all spatial tokens in the frame.
            q_mats = q_mats[:, :, :, None, None].expand(batch_size, 2, frame_size, height, width, 4, 4)
            k_mats = k_mats[:, :, :, None, None].expand(batch_size, 2, frame_size, height, width, 4, 4)
            out_mats = out_mats[:, :, :, None, None].expand(batch_size, 2, frame_size, height, width, 4, 4)
            return (
                rearrange(q_mats, "b two f h w i j -> (b f) (two h w) i j"),
                rearrange(k_mats, "b two f h w i j -> (b f) (two h w) i j"),
                rearrange(out_mats, "b two f h w i j -> (b f) (two h w) i j"),
            )

        if self.rope_type == "fbank_patch_prope":
            if control_camera_dit_input is None \
                or "fbank_patch_projmats" not in control_camera_dit_input \
                or "fbank_patch_inv_projmats" not in control_camera_dit_input:
                raise ValueError("fbank_patch_prope requires control_camera_dit_input['fbank_patch_projmats'] and 'fbank_patch_inv_projmats']")
            proj = control_camera_dit_input["fbank_patch_projmats"].to(device=device)
            inv_proj = control_camera_dit_input["fbank_patch_inv_projmats"].to(device=device)
            # Patch PRoPE is already token-local: [B, 2, F_token, H_token, W_token, 4, 4].
            expected = (batch_size, 2, frame_size, height, width, 4, 4)
            if tuple(proj.shape) != expected or tuple(inv_proj.shape) != expected:
                raise ValueError(
                    f"fbank_patch_prope matrices must be {expected}, "
                    f"got P={tuple(proj.shape)}, Pinv={tuple(inv_proj.shape)}"
                )
            proj = rearrange(proj, "b two f h w i j -> (b f) (two h w) i j")
            inv_proj = rearrange(inv_proj, "b two f h w i j -> (b f) (two h w) i j")
            # Return Q=P^T, K/V=P^-1, O=P in flattened token layout.
            return proj.transpose(-1, -2), inv_proj, proj

        return None, None, None

    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        control_camera_dit_input: Optional[dict[str, Any]] = None,
    ) -> torch.Tensor:
        """
        Run target/source pair spatial attention for one DiT block.

        Input:
            x:     [B, 2, F_token, H_token, W_token, D]
            freqs: [2*H_token*W_token, 1, head_dim/2], pair-attention RoPE freqs.
        Output:
            out: [B, 2, F_token, H_token, W_token, D]
        """
        batch_size, two, frame_size, height, width, dim = x.shape
        if two != 2:
            raise ValueError(f"FrameWiseAttention expects two branches, got {two}.")

        # Full PRoPE/relray use the UCPE PRoPE path instead of fbank channel surgery.
        if self.rope_type in ("prope", "relray"):
            return self.forward_prope(x, control_camera_dit_input, batch_size, frame_size, height, width)

        phase_emb = None
        if self.rope_type in REDIRECTOR_ROPE_TYPES:
            if control_camera_dit_input is None or "phase_emb" not in control_camera_dit_input:
                raise ValueError(f"{self.rope_type} requires control_camera_dit_input['phase_emb']")
            phase_emb = control_camera_dit_input["phase_emb"].to(dtype=x.dtype, device=x.device)
            expected_phase_shape = (batch_size, 2, frame_size, height, width, dim)
            if tuple(phase_emb.shape) != expected_phase_shape:
                raise ValueError(f"phase_emb must be {expected_phase_shape}, got {tuple(phase_emb.shape)}")

        # Matrix fbank variants provide per-token 4x4 transforms in flattened layout.
        spatial_len = height * width
        fbank_q_mats, fbank_k_mats, fbank_out_mats = self._prepare_fbank_matrices(
            control_camera_dit_input,
            batch_size,
            frame_size,
            height,
            width,
            x.device,
        )
        fbank_pairs = None
        freqs_for_qk = freqs
        if self.rope_type in FBANK_ROPE_TYPES:
            # fbank_pairs indexes complex pairs inside the temporal/f-bank RoPE axis.
            fbank_pairs = select_low_fbank_pairs(
                freqs,
                spatial_len,
                head_dim=self.head_dim,
                num_pairs=self.fbank_pairs,
                rope_type=self.rope_type,
            )
        if self.rope_type in FBANK_MATRIX_ROPE_TYPES:
            # Matrix fbank methods replace selected base RoPE pairs with camera geometry.
            freqs_for_qk = mask_fbank_pairs(freqs, fbank_pairs)

        # Pair attention is frame-wise: frames are folded into batch, target/source
        # spatial tokens are concatenated into one sequence.
        tokens = rearrange(x, "b two f h w d -> (b f) (two h w) d", two=2)
        # tokens/q/k/v: [(B*F_token), (2*H_token*W_token), D].
        q = self.norm_q(self.q(tokens))
        k = self.norm_k(self.k(tokens))
        v = self.v(tokens)

        if phase_emb is not None:
            # Learned phase methods consume control_adapter token features.
            phase = rearrange(phase_emb, "b two f h w d -> (b f) (two h w) d", two=2)
            phase_qk = self.rope_phase_qk(phase)
            phase_vo = self.rope_phase_vo(phase) if self.use_phase_vo else None
            if self.rope_type == "fbank_redirector":
                # fbank_redirector predicts only selected fbank phases, then scatters
                # them into the full complex-pair layout expected by rope_apply().
                phase_qk = scatter_fbank_phase(
                    phase_qk,
                    fbank_pairs,
                    num_heads=self.num_heads,
                    complex_pairs=self.head_dim // 2,
                    label="fbank_redirector qk",
                )
                if phase_vo is not None:
                    phase_vo = scatter_fbank_phase(
                        phase_vo,
                        fbank_pairs,
                        num_heads=self.num_heads,
                        complex_pairs=self.head_dim // 2,
                        label="fbank_redirector vo",
                    )
            q = rope_apply(q, freqs, self.num_heads, phase_qk)
            k = rope_apply(k, freqs, self.num_heads, phase_qk)
            if phase_vo is not None:
                # V/O closed loop: V gets inverse phase, attention output gets phase back.
                v = rope_apply(v, None, self.num_heads, -phase_vo)
            out = self.attn(q, k, v)
            if phase_vo is not None and self.rope_type == "fbank_redirector":
                # fbank_redirector follows the formula-level value-space closed loop:
                # undo the V phase before the learned output projection mixes channels.
                out = rope_apply(out, None, self.num_heads, phase_vo)
            out = self.o(out)
            if phase_vo is not None and self.rope_type == "redirector_phase":
                # redirector_phase follows the official ReDirector code path.
                out = rope_apply(out, None, self.num_heads, phase_vo)
        else:
            # Non-learned f-bank methods use per-token 4x4 camera transforms.
            q = rope_apply(q, freqs_for_qk, self.num_heads)
            k = rope_apply(k, freqs_for_qk, self.num_heads)

            if self.rope_type in FBANK_MATRIX_ROPE_TYPES:
                # Matrix methods apply camera geometry only to selected real channels.
                q = apply_fbank_4x4(q, fbank_q_mats, fbank_pairs, num_heads=self.num_heads, label=self.rope_type)
                k = apply_fbank_4x4(k, fbank_k_mats, fbank_pairs, num_heads=self.num_heads, label=self.rope_type)
                if self.fbank_apply_vo:
                    v = apply_fbank_4x4(v, fbank_k_mats, fbank_pairs, num_heads=self.num_heads, label=self.rope_type)

            out = self.attn(q, k, v)
            if self.rope_type in FBANK_MATRIX_ROPE_TYPES and self.fbank_apply_vo:
                out = apply_fbank_4x4(out, fbank_out_mats, fbank_pairs, num_heads=self.num_heads, label=self.rope_type)
            out = self.o(out)

        # Restore the block-local pair grid layout consumed by WanVideoBlock.
        return rearrange(
            out,
            "(b f) (two h w) d -> b two f h w d",
            b=batch_size,
            f=frame_size,
            two=2,
            h=height,
            w=width,
        )

    def forward_prope(
        self,
        x: torch.Tensor,
        control_camera_dit_input: Optional[dict[str, Any]],
        batch_size: int,
        frame_size: int,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """
        Run full PRoPE or relray attention using the UCPE PRoPE implementation.

        Input:
            x: [B, 2, F_token, H_token, W_token, D]
        Internal token layout:
            tokens:   [(B*F_token), (2*H_token*W_token), D]
            q/k/v:    [(B*F_token), num_heads, (2*H_token*W_token), head_dim]
            viewmats: [(B*F_token), 2 or 2*H_token*W_token, 4, 4]
        Output:
            out: [B, 2, F_token, H_token, W_token, D]
        """
        if control_camera_dit_input is None:
            raise ValueError(f"rope_type={self.rope_type!r} requires control_camera_dit_input")

        viewmats = control_camera_dit_input["viewmats"].to(device=x.device)
        is_relray = self.rope_type == "relray"
        if is_relray:
            # relray has one ray-local matrix per target/source spatial token.
            if viewmats.ndim != 7:
                raise ValueError(f"relray viewmats must be [B,2,F,H,W,4,4], got {tuple(viewmats.shape)}")
            viewmats = rearrange(viewmats, "b two f h w i j -> (b f) (two h w) i j")
        elif viewmats.ndim == 5:
            # prope has one camera-level view matrix per target/source branch.
            viewmats = rearrange(viewmats, "b two f i j -> (b f) two i j")
        expected_views = 2 * height * width if is_relray else 2
        if viewmats.shape[:2] != (batch_size * frame_size, expected_views):
            raise ValueError(f"{self.rope_type} viewmats shape mismatch: {tuple(viewmats.shape)}")

        K = control_camera_dit_input.get("K")
        if is_relray and K is not None:
            raise ValueError("relray control_camera_dit_input should not pass K; ray-local viewmats already encode ray geometry")
        if K is not None:
            K = K.to(device=x.device)
            if K.ndim == 4:
                # K: [B, 2, 3, 3] -> [(B*F_token), 2, 3, 3].
                K = K[:, None].expand(batch_size, frame_size, 2, 3, 3).reshape(batch_size * frame_size, 2, 3, 3)
            elif K.ndim == 5:
                # K: [B, 2, F_token, 3, 3] -> [(B*F_token), 2, 3, 3].
                K = rearrange(K, "b two f i j -> (b f) two i j")
            if K.shape[:2] != (batch_size * frame_size, 2):
                raise ValueError(f"prope K shape mismatch: {tuple(K.shape)}")

        image_height = int(control_camera_dit_input["image_height"])
        image_width = int(control_camera_dit_input["image_width"])

        def to_heads(tokens: torch.Tensor, projection: nn.Linear, norm: Optional[nn.Module] = None) -> torch.Tensor:
            tokens = projection(tokens)
            if norm is not None:
                tokens = norm(tokens)
            # [Bf, S, D] -> [Bf, num_heads, S, head_dim].
            return rearrange(tokens, "b s (n d) -> b n s d", n=self.num_heads)

        def from_heads(tokens: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            # [Bf, num_heads, S, head_dim] -> [Bf, S, D].
            return rearrange(tokens, "b n s d -> b s (n d)").to(dtype=dtype)

        def rope_coeffs() -> tuple[Optional[tuple[torch.Tensor, torch.Tensor]], Optional[tuple[torch.Tensor, torch.Tensor]]]:
            if not is_relray:
                return None, None
            # relray already uses ray-local matrices, so K is omitted. We still keep
            # the h/w RoPE terms from UCPE PRoPE for spatial ordering inside each frame.
            positions_x = torch.cat(
                [
                    torch.tile(torch.arange(width, device=x.device), (height,)),
                    torch.tile(torch.arange(width, device=x.device), (height,)),
                ],
                dim=0,
            )
            positions_y = torch.cat(
                [
                    torch.repeat_interleave(torch.arange(height, device=x.device), width),
                    torch.repeat_interleave(torch.arange(height, device=x.device), width),
                ],
                dim=0,
            )
            return (
                _rope_precompute_coeffs(positions_x, freq_base=100.0, freq_scale=1.0, feat_dim=self.head_dim // 4, dtype=viewmats.dtype),
                _rope_precompute_coeffs(positions_y, freq_base=100.0, freq_scale=1.0, feat_dim=self.head_dim // 4, dtype=viewmats.dtype),
            )

        # Same pair-attention sequence layout as forward(): one frame per batch item.
        tokens = rearrange(x, "b two f h w d -> (b f) (two h w) d", two=2)
        q = to_heads(tokens, self.q, self.norm_q)
        k = to_heads(tokens, self.k, self.norm_k)
        v = to_heads(tokens, self.v)

        if is_relray:
            coeffs_x, coeffs_y = rope_coeffs()
            # _prepare_apply_fns accepts per-token viewmats when viewmats.shape[1] == S.
            apply_q, apply_kv, apply_o = _prepare_apply_fns(
                head_dim=self.head_dim,
                viewmats=viewmats,
                Ks=None,
                patches_x=width,
                patches_y=height,
                image_width=image_width,
                image_height=image_height,
                coeffs_x=coeffs_x,
                coeffs_y=coeffs_y,
            )
            out = torch.nn.functional.scaled_dot_product_attention(apply_q(q), apply_kv(k), apply_kv(v))
            out = apply_o(out)
        else:
            # Original PRoPE path: prope_torch builds P, P^T, and P^-1 internally.
            out = prope_dot_product_attention(
                q,
                k,
                v,
                viewmats=viewmats,
                Ks=K,
                patches_x=width,
                patches_y=height,
                image_width=image_width,
                image_height=image_height,
            )

        out = self.o(from_heads(out, tokens.dtype))
        # Restore [B, 2, F_token, H_token, W_token, D].
        return rearrange(
            out,
            "(b f) (two h w) d -> b two f h w d",
            b=batch_size,
            f=frame_size,
            two=2,
            h=height,
            w=width,
        )

class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.relu(self.conv1(x)))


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
        self.residual_blocks = nn.Sequential(*[ResidualBlock(out_dim) for _ in range(num_residual_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, frames, height, width = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(batch * frames, channels, height, width)
        x = self.pixel_unshuffle(x)
        x = self.residual_blocks(self.conv(x))
        x = x.view(batch, frames, x.shape[1], x.shape[2], x.shape[3])
        return x.permute(0, 2, 1, 3, 4)


# -----------------------------------------------------------------------------
# DiT patching and training utilities
# -----------------------------------------------------------------------------

def configure_dit(dit: nn.Module, config: CameraControlConfig) -> None:
    """Patch a Wan DiT with pair attention and camera injection modules."""
    dim = dit.blocks[0].self_attn.q.weight.shape[0]
    dit.camera_control_config = config
    dit.rope_type = config.rope_type

    if config.camera_injection == "control_adapter":
        dit.control_adapter = SimpleAdapter(
            24,
            dim,
            kernel_size=dit.patch_size[1:],
            stride=dit.patch_size[1:],
            downscale_factor=config.plucker_downscale_factor,
        )
        # Zero-initialized phase heads need nonzero inputs to receive gradients.
        if config.control_adapter_add_tokens or config.rope_type not in REDIRECTOR_ROPE_TYPES:
            nn.init.zeros_(dit.control_adapter.conv.weight)
            nn.init.zeros_(dit.control_adapter.conv.bias)
        for residual_block in dit.control_adapter.residual_blocks:
            nn.init.zeros_(residual_block.conv2.weight)
            nn.init.zeros_(residual_block.conv2.bias)
        if config.control_adapter_init_path:
            load_control_adapter(dit, config.control_adapter_init_path)
    else:
        dit.control_adapter = None
    dit.control_adapter_add_tokens = config.control_adapter_add_tokens
    dit.control_adapter_return_tokens = config.rope_type in REDIRECTOR_ROPE_TYPES

    for block in dit.blocks:
        # One frame-wise target/source attention module per Wan block.
        block.frame_wise_attn = FrameWiseAttention(
            block.self_attn.dim,
            block.self_attn.num_heads,
            rope_type=config.rope_type,
            fbank_pairs=config.fbank_pairs,
            fbank_apply_vo=config.fbank_apply_vo,
        )
        block.frame_wise_attn.load_state_dict(block.self_attn.state_dict(), strict=False)

        if hasattr(block, "cam_encoder"):
            delattr(block, "cam_encoder")
        if config.camera_injection == "pose_mlp":
            block.cam_encoder = nn.Linear(16, dim)
            block.cam_encoder.weight.data.zero_()
            block.cam_encoder.bias.data.zero_()

def load_control_adapter(dit: nn.Module, path: str) -> None:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(path, device="cpu")
    else:
        state_dict = torch.load(path, map_location="cpu")
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    candidates = {}
    for name, value in state_dict.items():
        if name.startswith("control_adapter."):
            candidates[name[len("control_adapter.") :]] = value
        elif ".control_adapter." in name:
            candidates[name.split(".control_adapter.", 1)[1]] = value
        elif name.startswith("shared_plucker_encoder."):
            candidates[name[len("shared_plucker_encoder.") :]] = value
    if not candidates:
        raise ValueError(f"No compatible control_adapter weights found in {path}")

    missing, unexpected = dit.control_adapter.load_state_dict(candidates, strict=False)
    print(f"Loaded control_adapter from {path}; missing={len(missing)}, unexpected={len(unexpected)}")


# -----------------------------------------------------------------------------
# Batch camera-condition builders
# -----------------------------------------------------------------------------


def source_relative_camera_pair(
    c2w_pair: torch.Tensor,
    reference_mode: CameraReferenceMode = "per_frame",
) -> torch.Tensor:
    """Express target/source c2w cameras in a per-frame or source-first-frame reference."""
    if c2w_pair.ndim != 5 or c2w_pair.shape[1] != 2:
        raise ValueError(f"c2w_pair must be [B,2,F,4,4], got {tuple(c2w_pair.shape)}")
    target_c2w = c2w_pair[:, 0]
    source_c2w = c2w_pair[:, 1]

    if reference_mode == "source_first_frame":
        source_first_inv = invert_se3(source_c2w[:, :1])
        return torch.stack([source_first_inv @ target_c2w, source_first_inv @ source_c2w], dim=1)
    if reference_mode != "per_frame":
        raise ValueError(f"Unsupported camera reference mode: {reference_mode!r}")

    rel_target_c2w = invert_se3(source_c2w) @ target_c2w
    batch_size, frames = rel_target_c2w.shape[:2]
    identity_c2w = torch.eye(4, device=c2w_pair.device, dtype=c2w_pair.dtype).view(1, 1, 4, 4)
    return torch.stack([rel_target_c2w, identity_c2w.repeat(batch_size, frames, 1, 1)], dim=1)


def token_grid_from_latent_shape(latent_shape: tuple[int, int, int], patch_size: tuple[int, int, int]) -> tuple[int, int, int]:
    frame_size, latent_height, latent_width = latent_shape
    patch_frame, patch_height, patch_width = patch_size
    if frame_size % patch_frame or latent_height % patch_height or latent_width % patch_width:
        raise ValueError(f"latent_shape={latent_shape} must be divisible by patch_size={patch_size}")
    return frame_size // patch_frame, latent_height // patch_height, latent_width // patch_width


def prepare_camera_control_inputs(
    intrinsics: torch.Tensor,
    c2w_frames: torch.Tensor,
    config: CameraControlConfig,
    *,
    image_height: int,
    image_width: int,
    latent_shape: Optional[tuple[int, int, int]] = None,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    device: torch.device | str,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Prepare UCPE-style camera inputs for the DiT.

    Convert raw target/source intrinsics and camera poses into the representation
    required by the configured camera injection and RoPE method. Camera methods
    use synchronized source-relative poses unless an explicit reference mode is
    configured.
    """
    # Raw camera tensors from dataset/pipeline.
    # intrinsics: [B, 2, 4], branch order [target, source], values [fx, fy, cx, cy].
    # c2w_frames: [B, 2, F_video, 4, 4], branch order [target, source].
    intrinsics = intrinsics.to(device=device, dtype=torch.float32)
    c2w_frames = c2w_frames.to(device=device, dtype=torch.float32)
    control_camera_dit_input: Optional[dict[str, Any]] = None
    control_camera_latents_input: Optional[torch.Tensor] = None

    c2w_latent_pair = None

    if config.camera_injection == "pose_mlp":
        # Wan VAE temporal stride is 4. For 81 video frames this gives 21 latent frames.
        # c2w_latent: [B, 2, F_latent, 4, 4].
        c2w_latent = c2w_frames[:, :, ::4].contiguous()
        # c2w_latent_pair: [B, 2, F_latent, 4, 4], branch order [target, source].
        c2w_latent_pair = source_relative_camera_pair(c2w_latent)
        batch_size, _, latent_frames = c2w_latent_pair.shape[:3]
        # pose12: [B, 2, F_latent, 12], flattened first 3 rows of each c2w.
        pose12 = c2w_latent_pair[:, :, :, :3, :].reshape(batch_size, 2, latent_frames, 12)
        # Existing pose_mlp weights expect all four intrinsics divided by 2*cx.
        normalized_intrinsics = intrinsics / (intrinsics[:, :, 2:3].clamp(min=1e-6) * 2)
        normalized_intrinsics = normalized_intrinsics[:, :, None].expand(batch_size, 2, latent_frames, 4)
        control_camera_dit_input = {}
        # cam_emb: [B, 2, F_latent, 16], consumed by block.cam_encoder.
        control_camera_dit_input["cam_emb"] = torch.cat([normalized_intrinsics, pose12], dim=-1).to(dtype=dtype)

    elif config.camera_injection == "control_adapter":
        # Dense Plucker injection starts from full video-frame cameras.
        # build_pixel_plucker_input packs 4 video frames into one latent-frame map.
        # c2w_full_pair: [B, 2, F_video, 4, 4].
        c2w_full_pair = source_relative_camera_pair(c2w_frames)
        plucker_target = build_pixel_plucker_input(intrinsics[:, 0], c2w_full_pair[:, 0], image_height, image_width)
        plucker_reference = build_pixel_plucker_input(intrinsics[:, 1], c2w_full_pair[:, 1], image_height, image_width)
        # plucker_pair: [B, 2, 24, F_latent, H_image, W_image].
        plucker_pair = torch.stack([plucker_target, plucker_reference], dim=1).to(dtype=dtype)
        # Used by dit.patchify(); adapter output can be added to visual tokens.
        control_camera_latents_input = plucker_pair

    if config.rope_type == "prope":
        if control_camera_dit_input is None:
            control_camera_dit_input = {}
        if c2w_latent_pair is None:
            # Camera-level PRoPE uses the latent camera timeline.
            # c2w_latent_pair: [B, 2, F_latent, 4, 4].
            c2w_latent = c2w_frames[:, :, ::4].contiguous()
            c2w_latent_pair = source_relative_camera_pair(c2w_latent)
        # K: [B, 2, 3, 3], pixel-space intrinsics shared across latent frames.
        K = torch.zeros(*intrinsics.shape[:-1], 3, 3, device=intrinsics.device, dtype=intrinsics.dtype)
        K[..., 0, 0] = intrinsics[..., 0]
        K[..., 1, 1] = intrinsics[..., 1]
        K[..., 0, 2] = intrinsics[..., 2]
        K[..., 1, 2] = intrinsics[..., 3]
        K[..., 2, 2] = 1
        # [ fx   0  cx ]
        # [  0  fy  cy ]
        # [  0   0   1 ]

        # viewmats: [B, 2, F_latent, 4, 4], camera<-world for PRoPE.
        control_camera_dit_input.update(
            {
                "viewmats": invert_se3(c2w_latent_pair).to(dtype=dtype),
                "K": K.to(dtype=dtype),
                "image_height": image_height,
                "image_width": image_width,
            }
        )

    if config.rope_type == "relray" or config.rope_type in ("fbank_relray", "fbank_rerope", "fbank_patch_prope"):
        if control_camera_dit_input is None:
            control_camera_dit_input = {}
        if latent_shape is None:
            raise ValueError(f"rope_type={config.rope_type!r} requires latent_shape")
        token_frames, token_height, token_width = token_grid_from_latent_shape(latent_shape, patch_size)
        # Token-level methods use latent cameras, then DiT temporal patch sampling.
        c2w_latent = c2w_frames[:, :, ::4].contiguous()
        c2w_token = c2w_latent[:, :, :: patch_size[0]].contiguous()
        # A common reference change cancels within synchronized P2-RoPE.
        # Keep the coordinate convention for checkpoint compatibility.
        reference_mode = config.camera_reference_mode if config.rope_type == "fbank_patch_prope" else "per_frame"
        c2w_pair = source_relative_camera_pair(c2w_token, reference_mode=reference_mode)
        if c2w_pair.shape[2] != token_frames:
            raise ValueError(f"{config.rope_type} camera frames={c2w_pair.shape[2]} do not match token_frames={token_frames}")

        if config.rope_type == "relray":
            # ray_directions: [B, 2, H_token, W_token, 3].
            # viewmats: [B, 2, F_token, H_token, W_token, 4, 4].
            ray_directions = build_token_ray_directions(intrinsics, token_height, token_width, image_height, image_width)
            control_camera_dit_input.update(
                {
                    "viewmats": world_to_ray_mats(ray_directions, c2w_pair).to(dtype=dtype),
                    "image_height": image_height,
                    "image_width": image_width,
                    "token_grid": (token_frames, token_height, token_width),
                }
            )
        elif config.rope_type == "fbank_relray":
            # fbank_raymats: [B, 2, F_token, H_token, W_token, 4, 4].
            ray_directions = build_token_ray_directions(intrinsics, token_height, token_width, image_height, image_width)
            control_camera_dit_input["fbank_raymats"] = world_to_ray_mats(ray_directions, c2w_pair).to(dtype=dtype)
        elif config.rope_type == "fbank_rerope":
            # q/k mats: [B, 2, F_token, 4, 4].
            q_mats, k_mats = build_rerope_projection_mats(intrinsics, c2w_pair, image_height, image_width)
            control_camera_dit_input["fbank_rerope_qmats"] = q_mats.to(dtype=dtype)
            control_camera_dit_input["fbank_rerope_kmats"] = k_mats.to(dtype=dtype)
        elif config.rope_type == "fbank_patch_prope":
            # proj/inv_proj: [B, 2, F_token, H_token, W_token, 4, 4].
            proj, inv_proj = build_patch_projection_mats(
                intrinsics,
                c2w_pair,
                token_height,
                token_width,
                image_height,
                image_width,
            )
            control_camera_dit_input["fbank_patch_projmats"] = proj.to(dtype=dtype)
            control_camera_dit_input["fbank_patch_inv_projmats"] = inv_proj.to(dtype=dtype)
        control_camera_dit_input["token_grid"] = (token_frames, token_height, token_width)

    return {
        "control_camera_dit_input": control_camera_dit_input,
        "control_camera_latents_input": control_camera_latents_input,
    }
