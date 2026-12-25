"""Camera geometry builders used by camera-control variants."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .prope_torch import _invert_K, _lift_K


def invert_se3(c2w: torch.Tensor) -> torch.Tensor:
    """
    Invert camera-to-world SE(3) transforms.

    Input:
        c2w: [*, 4, 4]
    Output:
        w2c: [*, 4, 4]
    """
    rotation = c2w[..., :3, :3]
    translation = c2w[..., :3, 3:4]
    rotation_inv = rotation.transpose(-1, -2)
    out = torch.zeros_like(c2w)
    out[..., :3, :3] = rotation_inv
    out[..., :3, 3:4] = -(rotation_inv @ translation)
    out[..., 3, 3] = 1
    return out


def build_pixel_plucker_input(intrinsic: torch.Tensor, c2w: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    Build dense pixel-space Plucker rays and pack every 4 video frames into channels.

    Input:
        intrinsic:    [B, 4] = [fx, fy, cx, cy]
        c2w:          [B, F_video, 4, 4]
        height:       image_height
        width:        image_width
    Output:
        pixel_plucker: [B, 24, F_latent, image_height, image_width]
    """
    batch, frames = c2w.shape[:2]
    K = intrinsic.unsqueeze(1).expand(batch, frames, 4).to(device=c2w.device, dtype=c2w.dtype)
    j, i = torch.meshgrid(
        torch.linspace(0, height - 1, height, device=c2w.device, dtype=c2w.dtype),
        torch.linspace(0, width - 1, width, device=c2w.device, dtype=c2w.dtype),
        indexing="ij",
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
    plucker = torch.cat([torch.linalg.cross(rays_o, rays_d, dim=-1), rays_d], dim=-1)
    plucker = plucker.reshape(batch, frames, height, width, 6)  # [B, F_video, image_height, image_width, 6]
    plucker = plucker.permute(0, 4, 1, 2, 3).contiguous()  # [B, 6, F_video, image_height, image_width]
    plucker = torch.cat([plucker[:, :, 0:1].repeat_interleave(4, dim=2), plucker[:, :, 1:]], dim=2)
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
    )  # [B, 24, F_latent, image_height, image_width]


def build_token_ray_directions(
    intrinsics: torch.Tensor,
    token_height: int,
    token_width: int,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    """
    Build normalized camera-space ray directions for each token center.

    Input:
        intrinsics:                  [B, 2, 4] = [fx, fy, cx, cy]
        token_height/token_width:    token grid size
        image_height/image_width:    pixel-space image size
    Output:
        directions_cam: [B, 2, token_height, token_width, 3]
    """
    batch_size, branches = intrinsics.shape[:2]
    device = intrinsics.device
    dtype = intrinsics.dtype
    y, x = torch.meshgrid(
        torch.arange(token_height, device=device, dtype=dtype),
        torch.arange(token_width, device=device, dtype=dtype),
        indexing="ij",
    )
    pixel_x = (x + 0.5) * (image_width / token_width)
    pixel_y = (y + 0.5) * (image_height / token_height)
    pixel_x = pixel_x.view(1, 1, token_height, token_width).expand(batch_size, branches, token_height, token_width)
    pixel_y = pixel_y.view(1, 1, token_height, token_width).expand(batch_size, branches, token_height, token_width)

    fx, fy, cx, cy = intrinsics.view(batch_size, branches, 1, 1, 4).unbind(dim=-1)
    rays = torch.stack(
        [
            (pixel_x - cx) / fx.clamp(min=1e-6),
            (pixel_y - cy) / fy.clamp(min=1e-6),
            torch.ones_like(pixel_x),
        ],
        dim=-1,
    )
    return F.normalize(rays, dim=-1, eps=1e-6)  # [B, 2, token_height, token_width, 3]


def world_to_ray_mats(directions_cam: torch.Tensor, c2w: torch.Tensor) -> torch.Tensor:
    """
    Construct per-ray world-to-local-ray transforms.

    Input:
        directions_cam: [B, 2, token_height, token_width, 3]
        c2w:            [B, 2, F_token, 4, 4]
    Output:
        raymats: [B, 2, F_token, token_height, token_width, 4, 4]
    """
    batch_size, branches, token_height, token_width, _ = directions_cam.shape
    frame_size = c2w.shape[2]
    rotation = c2w[..., :3, :3]
    translation = c2w[..., :3, 3]

    directions_world = torch.einsum("btfij,bthwj->btfhwi", rotation, directions_cam)
    z_ray = F.normalize(directions_world, dim=-1, eps=1e-6)
    cam_y = rotation[..., :, 1].view(batch_size, branches, frame_size, 1, 1, 3).expand_as(z_ray)
    x_ray = F.normalize(torch.linalg.cross(cam_y, z_ray, dim=-1), dim=-1, eps=1e-6)
    y_ray = F.normalize(torch.linalg.cross(z_ray, x_ray, dim=-1), dim=-1, eps=1e-6)

    rotation_local_to_world = torch.stack([x_ray, y_ray, z_ray], dim=-1)
    rotation_world_to_local = rotation_local_to_world.transpose(-1, -2)
    translation_world = translation.view(batch_size, branches, frame_size, 1, 1, 3)
    translation_world_to_local = -torch.einsum(
        "btfhwij,btfhwj->btfhwi",
        rotation_world_to_local,
        translation_world.expand_as(z_ray),
    )

    raymats = torch.zeros(batch_size, branches, frame_size, token_height, token_width, 4, 4, device=c2w.device, dtype=c2w.dtype)
    raymats[..., :3, :3] = rotation_world_to_local
    raymats[..., :3, 3] = translation_world_to_local
    raymats[..., 3, 3] = 1
    return raymats


def build_rerope_projection_mats(
    intrinsics: torch.Tensor,
    c2w: torch.Tensor,
    image_height: int,
    image_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build camera-level ReRoPE projective Q/K transforms.

    Input:
        intrinsics:                 [B, 2, 4] = [fx, fy, cx, cy]
        c2w:                        [B, 2, F_token, 4, 4]
        image_height/image_width:   pixel-space image size
    Output:
        q_mats: [B, 2, F_token, 4, 4]
        k_mats: [B, 2, F_token, 4, 4]
    """
    K = torch.zeros(*intrinsics.shape[:-1], 3, 3, device=intrinsics.device, dtype=intrinsics.dtype)
    K[..., 0, 0] = intrinsics[..., 0]
    K[..., 1, 1] = intrinsics[..., 1]
    K[..., 0, 2] = intrinsics[..., 2]
    K[..., 1, 2] = intrinsics[..., 3]
    K[..., 2, 2] = 1

    K_norm = torch.zeros_like(K)
    K_norm[..., 0, 0] = K[..., 0, 0] / image_width
    K_norm[..., 1, 1] = K[..., 1, 1] / image_height
    K_norm[..., 0, 2] = K[..., 0, 2] / image_width - 0.5
    K_norm[..., 1, 2] = K[..., 1, 2] / image_height - 0.5
    K_norm[..., 2, 2] = 1

    viewmats = invert_se3(c2w)
    projection = _lift_K(K_norm)[:, :, None] @ viewmats

    q_mats = projection.transpose(-1, -2)  # P^T
    k_mats = c2w @ _lift_K(_invert_K(K_norm))[:, :, None]  # P^-1
    return q_mats, k_mats


def build_patch_projection_mats(
    intrinsics: torch.Tensor,
    c2w: torch.Tensor,
    token_height: int,
    token_width: int,
    image_height: int,
    image_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build patch-centered projective Q/K and inverse V/O transforms.

    Input:
        intrinsics:                 [B, 2, 4] = [fx, fy, cx, cy]
        c2w:                        [B, 2, F_token, 4, 4]
        token_height/token_width:   token grid size
        image_height/image_width:   pixel-space image size
    Output:
        proj:     [B, 2, F_token, token_height, token_width, 4, 4]
        inv_proj: [B, 2, F_token, token_height, token_width, 4, 4]
    """
    batch_size, branches = intrinsics.shape[:2]
    device = intrinsics.device
    dtype = intrinsics.dtype

    K = torch.zeros(batch_size, branches, 3, 3, device=device, dtype=dtype)
    K[..., 0, 0] = intrinsics[..., 0]
    K[..., 1, 1] = intrinsics[..., 1]
    K[..., 0, 2] = intrinsics[..., 2]
    K[..., 1, 2] = intrinsics[..., 3]
    K[..., 2, 2] = 1

    y, x = torch.meshgrid(
        torch.arange(token_height, device=device, dtype=dtype),
        torch.arange(token_width, device=device, dtype=dtype),
        indexing="ij",
    )
    patch_w = image_width / token_width
    patch_h = image_height / token_height
    center_x = (x + 0.5) * patch_w
    center_y = (y + 0.5) * patch_h

    # Patch-dependent origin, full-image normalized scale:
    # u_local = (u_full - center_x) / image_width.
    crop = torch.zeros(token_height, token_width, 3, 3, device=device, dtype=dtype)
    crop[..., 0, 0] = 1.0 / image_width
    crop[..., 1, 1] = 1.0 / image_height
    crop[..., 0, 2] = -center_x / image_width
    crop[..., 1, 2] = -center_y / image_height
    crop[..., 2, 2] = 1.0

    patch_K = crop.view(1, 1, token_height, token_width, 3, 3) @ K[:, :, None, None]
    viewmats = invert_se3(c2w)
    proj = _lift_K(patch_K)[:, :, None] @ viewmats[:, :, :, None, None]
    inv_proj = c2w[:, :, :, None, None] @ _lift_K(_invert_K(patch_K))[:, :, None]
    return proj, inv_proj
