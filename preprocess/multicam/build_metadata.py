#!/usr/bin/env python3
"""Build the per-video MultiCamVideo inventory used by cache and training datasets."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


SPLIT = "train"
CAPTION_FILE_NAME = "caption.txt"
CAMERA_FILE_NAME = "camera_extrinsics.json"
METADATA_FILE_NAME = "metadata_multicam_train.csv"
METADATA_COLUMNS = ("file_name", "setting", "focal_mm", "scene", "camera", "camera_file", "text")
EXPECTED_CAMERAS = tuple(f"cam{camera_id:02d}" for camera_id in range(1, 11))
EXPECTED_FRAMES = 81


def validate_camera_file(camera_path: Path) -> None:
    """Check that every video frame contains all ten camera trajectories."""
    with camera_path.open("r", encoding="utf-8") as handle:
        camera_data = json.load(handle)
    for frame_index in range(EXPECTED_FRAMES):
        frame_name = f"frame{frame_index}"
        if frame_name not in camera_data:
            raise KeyError(f"{camera_path} missing {frame_name}")
        missing = set(EXPECTED_CAMERAS) - set(camera_data[frame_name])
        if missing:
            raise KeyError(f"{camera_path} {frame_name} missing cameras: {sorted(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MultiCamVideo metadata")
    parser.add_argument("--dataset_root", type=Path, required=True)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    train_root = dataset_root / SPLIT
    rows = []
    for setting_dir in sorted(train_root.glob("f*_aperture*")):
        match = re.match(r"^f(\d+)_aperture", setting_dir.name)
        if match is None:
            continue
        focal_mm = int(match.group(1))
        for scene_dir in sorted(path for path in setting_dir.glob("scene*") if path.is_dir()):
            caption_path = scene_dir / CAPTION_FILE_NAME
            camera_path = scene_dir / "cameras" / CAMERA_FILE_NAME
            if not caption_path.exists():
                raise FileNotFoundError(f"Missing caption: {caption_path}")
            if not camera_path.exists():
                raise FileNotFoundError(f"Missing camera JSON: {camera_path}")
            validate_camera_file(camera_path)
            text = caption_path.read_text(encoding="utf-8").strip()
            if not text:
                raise ValueError(f"Empty caption: {caption_path}")

            videos = sorted((scene_dir / "videos").glob("cam*.mp4"))
            camera_names = {video_path.stem for video_path in videos}
            if camera_names != set(EXPECTED_CAMERAS):
                missing = sorted(set(EXPECTED_CAMERAS) - camera_names)
                extra = sorted(camera_names - set(EXPECTED_CAMERAS))
                raise ValueError(f"Incomplete camera videos in {scene_dir}: missing={missing}, extra={extra}")
            for video_path in videos:
                rows.append(
                    {
                        "file_name": video_path.relative_to(dataset_root).as_posix(),
                        "setting": setting_dir.name,
                        "focal_mm": focal_mm,
                        "scene": scene_dir.name,
                        "camera": video_path.stem,
                        "camera_file": camera_path.relative_to(dataset_root).as_posix(),
                        "text": text,
                    }
                )

    if not rows:
        raise ValueError(f"No MultiCamVideo samples found under {train_root}")
    metadata_path = dataset_root / METADATA_FILE_NAME
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metadata rows: {len(rows)}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
