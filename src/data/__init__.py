"""Dataset modules and shared cache-path helpers for SwiftCam."""

from __future__ import annotations

from pathlib import Path


def make_pth_path(
    path: str | Path,
    height: int,
    width: int,
    num_frames: int,
    base_model_tag: str = "",
) -> str:
    """Return the tensor-cache path that corresponds to one source video path.

    Historical 81x480x832 caches keep the plain
    ``video.mp4.tensors.pth`` suffix. Other resolutions/frame counts/model
    families are encoded into the suffix prefix to avoid cache collisions.
    """
    path = str(path)
    if num_frames == 81 and height == 480 and width == 832:
        prefix = ""
    else:
        prefix = f"{num_frames}x{height}x{width}_"
    if base_model_tag:
        prefix += f"{base_model_tag}_"
    return path + f".{prefix}tensors.pth"
