"""Validate a single camera request without importing PyTorch."""

from __future__ import annotations

import json
import math
from typing import Any

GENERIC_CAMERA_FORMAT = "swiftcam_generic_camera_pack_v1"


def is_syncmotion_camera(data):
    """Recognize world-space SyncMotion views, including the original v1 files."""
    if data.get("extrinsics_type") != "c2w":
        return False
    system = data.get("coordinate_system")
    if data.get("schema") == "swiftcam_syncmotion_camera_v1":
        return system == "right_forward_up"
    # Original exports name the schema and both frames after the capture system.
    return bool(system) and (
        data.get("schema") == f"swiftcam_{system}_camera_v1"
        and data.get("camera_frame") == f"{system}_camera"
        and data.get("world_frame") == f"{system}_world"
    )


def resolve_camera(args):
    """Select one trajectory. SyncMotion stores world poses, camera packs store relative poses."""
    data = json.loads(args.camera.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a camera JSON object")
    if is_syncmotion_camera(data):
        if args.target or args.estimate_intrinsics:
            raise ValueError("SyncMotion uses calibrated views. Use --source-view and --target-view.")
        args.source_view = args.source_view or "main"
        args.target_view = args.target_view or "dynamic"
        if args.source_view == args.target_view:
            raise ValueError("Choose two different SyncMotion views")
        for name in (args.source_view, args.target_view):
            if len(data["views"].get(name, [])) < args.num_frames:
                raise ValueError(f"Missing SyncMotion view or too few frames for {name}")
        args.fps = args.fps or data.get("fps", 15)
        return "syncmotion"

    if args.source_view or args.target_view:
        raise ValueError("Use --target to select a trajectory in a source-relative camera pack")
    validate_generic_camera(data, args.camera)
    targets = data["targets"]
    if args.target is None and len(targets) == 1:
        args.target = next(iter(targets))
    if args.target not in targets:
        raise ValueError(f"Choose --target from {list(targets)}")
    target = targets[args.target]
    if len(target["c2w"]) < args.num_frames:
        raise ValueError(f"{args.camera} needs at least {args.num_frames} poses")
    if not args.estimate_intrinsics and any(v.get("intrinsics") is None for v in (data["source"], target)):
        raise ValueError("Supply source and target intrinsics or use --estimate-intrinsics")
    if args.fps is None:
        import av

        with av.open(str(args.video)) as video:
            args.fps = float(video.streams.video[0].average_rate or 30)
    return "generic"


def validate_generic_camera(camera_data, camera_path):
    if camera_data.get("format") != GENERIC_CAMERA_FORMAT:
        raise ValueError(f"{camera_path} format must be {GENERIC_CAMERA_FORMAT!r}")
    if camera_data.get("coordinate") != "opencv_c2w":
        raise ValueError(f"{camera_path} coordinate must be 'opencv_c2w'")
    if camera_data.get("pose_space") != "source_relative":
        raise ValueError(f"{camera_path} pose_space must be 'source_relative'")
    if not isinstance(camera_data.get("targets"), dict) or not camera_data["targets"]:
        raise ValueError(f"{camera_path} must contain a non-empty targets object")
    if not isinstance(camera_data.get("source"), dict):
        raise ValueError(f"{camera_path} must contain a source object")
    generic_camera_json_target_size(camera_data)
    if not isinstance(camera_data.get("translation_scale_applied", False), bool):
        raise ValueError(f"{camera_path} translation_scale_applied must be a boolean")
    for name, view in [("source", camera_data["source"]), *camera_data["targets"].items()]:
        if not isinstance(view, dict):
            raise ValueError(f"{camera_path}:{name} must be an object")
        intrinsics = view.get("intrinsics")
        if intrinsics is not None and (not _vector(intrinsics) or min(intrinsics[:2]) <= 0):
            raise ValueError(f"{camera_path}:{name} expected [fx, fy, cx, cy] with positive focal lengths")
    for name, target in camera_data["targets"].items():
        poses = target.get("c2w")
        if not isinstance(poses, list) or not poses:
            raise ValueError(f"{camera_path}:{name} expected a non-empty c2w list")
        for frame, pose in enumerate(poses):
            if (not isinstance(pose, list) or len(pose) != 4 or not all(map(_vector, pose))
                    or pose[3] != [0, 0, 0, 1]):
                raise ValueError(f"{camera_path}:{name} invalid 4x4 c2w at frame {frame}")


def _vector(values):
    return (isinstance(values, list) and len(values) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in values))


def generic_camera_json_target_size(camera_data: dict[str, Any]) -> tuple[int, int]:
    """Return the [width, height] resolution used when the camera pack was built."""
    target_size = camera_data.get("target_size")
    if not isinstance(target_size, list) or len(target_size) != 2:
        raise ValueError("Generic camera JSON must contain target_size=[width, height]")
    if any(type(v) is not int or v <= 0 for v in target_size):
        raise ValueError("target_size must contain two positive integers")
    return tuple(target_size)
