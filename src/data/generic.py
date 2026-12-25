"""Single-video preprocessing and source-relative camera geometry."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torchvision.transforms import functional as TF

from .syncmotion import adapt_intrinsics_to_target_size, load_camera_pair
from .inputs import generic_camera_json_target_size

_GEOCALIB_MODEL = None


def maybe_adapt_intrinsics(
    intrinsics: list[float] | tuple[float, float, float, float],
    camera_data: dict[str, Any],
    *,
    width: int,
    height: int,
) -> list[float]:
    """Adapt pixel intrinsics when inference resolution differs from JSON size."""
    source_width, source_height = generic_camera_json_target_size(camera_data)
    if source_width == int(width) and source_height == int(height):
        return [float(value) for value in intrinsics]
    return adapt_intrinsics_to_target_size(
        intrinsics,
        source_width=source_width,
        source_height=source_height,
        target_width=width,
        target_height=height,
    )


def estimate_image_intrinsics(image: Image.Image) -> list[float]:
    """Estimate one fixed pinhole intrinsic vector from the video's first frame."""
    global _GEOCALIB_MODEL

    from geocalib import GeoCalib

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _GEOCALIB_MODEL is None:
        _GEOCALIB_MODEL = GeoCalib(weights="pinhole").to(device).eval()

    image_tensor = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32, copy=True))
    image_tensor = image_tensor.permute(2, 0, 1).div_(255.0).to(device)
    # GeoCalib samples its initial bases on CPU. Keep calibration independent of the video seed.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        camera = _GEOCALIB_MODEL.calibrate(image_tensor)["camera"]
    vertical_fov = float(camera.vfov.reshape(-1)[0].item())
    width, height = image.size
    focal = height / (2.0 * math.tan(vertical_fov / 2.0))
    return [focal, focal, width / 2.0, height / 2.0]


def load_generic_camera_pair(
    camera_path: str | Path,
    target_name: str,
    *,
    num_frames: int,
    translation_scale: float,
    width: int,
    height: int,
    intrinsics_override: torch.Tensor | list[float] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one generic target/source camera pair in model-facing order.

    The generic camera pack already stores source-relative OpenCV c2w poses.
    The source branch is therefore identity for every frame, while the target
    branch is the selected trajectory from the JSON.
    """
    camera_data = json.loads(Path(camera_path).read_text())
    targets = camera_data["targets"]
    if target_name not in targets:
        raise ValueError(f"{camera_path} has no target named {target_name!r}")

    target = targets[target_name]
    c2w_values = target.get("c2w")
    if not isinstance(c2w_values, list) or len(c2w_values) < num_frames:
        raise ValueError(f"{camera_path}:{target_name} has fewer than {num_frames} c2w frames")

    if intrinsics_override is None:
        # Default behavior keeps the fixed intrinsics stored in the camera pack.
        source_intrinsics = maybe_adapt_intrinsics(
            camera_data["source"]["intrinsics"],
            camera_data,
            width=width,
            height=height,
        )
        target_intrinsics = maybe_adapt_intrinsics(
            target["intrinsics"],
            camera_data,
            width=width,
            height=height,
        )
    else:
        # A first-frame estimate describes the input lens and is shared by both branches.
        source_intrinsics = torch.as_tensor(intrinsics_override, dtype=torch.float32).tolist()
        target_intrinsics = source_intrinsics

    target_c2w = np.asarray(c2w_values[:num_frames], dtype=np.float64)
    if target_c2w.shape != (num_frames, 4, 4):
        raise ValueError(f"{camera_path}:{target_name} c2w must have shape [{num_frames},4,4]")
    if not bool(camera_data.get("translation_scale_applied", False)):
        if translation_scale == 0:
            raise ValueError("translation_scale must be non-zero")
        target_c2w[:, :3, 3] /= float(translation_scale)

    source_c2w = np.eye(4, dtype=np.float64)[None].repeat(num_frames, axis=0)
    intrinsics = torch.as_tensor([target_intrinsics, source_intrinsics], dtype=torch.float32)
    c2w_frames = torch.as_tensor(np.stack([target_c2w, source_c2w], axis=0), dtype=torch.float32)
    return intrinsics, c2w_frames


def load_video(path, *, num_frames, width, height, estimate_intrinsics=False):
    """Decode the first frames, resize to cover and center-crop to [C,T,H,W]."""
    frames = []
    intrinsics = None
    reader = imageio.get_reader(str(path), input_params=["-threads", "1"])
    try:
        for index in range(num_frames):
            try:
                image = Image.fromarray(reader.get_data(index))
            except (IndexError, RuntimeError) as exc:
                raise ValueError(f"Cannot read frame {index} of {num_frames} from {path}") from exc
            if index == 0 and estimate_intrinsics:
                intrinsics = adapt_intrinsics_to_target_size(
                    estimate_image_intrinsics(image), source_width=image.width, source_height=image.height,
                    target_width=width, target_height=height,
                )
            scale = max(width / image.width, height / image.height)
            image = TF.resize(image, [round(image.height * scale), round(image.width * scale)])
            frames.append(TF.to_tensor(TF.center_crop(image, [height, width])))
    finally:
        reader.close()
    video = rearrange(torch.stack(frames), "t c h w -> c t h w")
    return video.sub_(0.5).div_(0.5), intrinsics


def load_input(args):
    """Return source pixels and calibrated cameras in target/source order for either model."""
    size = dict(num_frames=args.num_frames, height=args.height, width=args.width)
    video, estimate = load_video(args.video, **size, estimate_intrinsics=args.estimate_intrinsics)
    if args.camera_format == "syncmotion":
        intrinsics, poses = load_camera_pair(
            args.camera, args.target_view, args.source_view, **size, translation_scale=args.translation_scale,
        )
    else:
        intrinsics, poses = load_generic_camera_pair(
            args.camera, args.target, **size, translation_scale=args.translation_scale,
            intrinsics_override=estimate,
        )
    return video, intrinsics, poses
