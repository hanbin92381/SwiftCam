"""MultiCamVideo datasets for cache pre-encoding and dynamic camera pairing."""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import torch
import torchvision
from einops import rearrange
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2
from tqdm import tqdm

from . import make_pth_path

try:
    from pytorch_lightning.utilities import rank_zero_info
except Exception:  # pragma: no cover
    rank_zero_info = print


# -----------------------------------------------------------------------------
# Camera path and raw geometry helpers
# -----------------------------------------------------------------------------


def intrinsic_from_focal_mm(focal_mm: float, height: int, width: int, sensor_size_mm: float = 23.76) -> torch.Tensor:
    """Build K for square inputs after resize-to-cover + center-crop."""
    focal_px = focal_mm * max(height, width) / sensor_size_mm
    return torch.tensor([focal_px, focal_px, width * 0.5, height * 0.5], dtype=torch.float32)


def parse_matrix(matrix_str: str) -> np.ndarray:
    rows = matrix_str.strip().split("] [")
    matrix = []
    for row in rows:
        row = row.replace("[", "").replace("]", "")
        matrix.append([float(x) for x in row.split()])
    return np.array(matrix, dtype=np.float32)


def camera_matrix_to_c2w(matrix: np.ndarray, translation_offset: float) -> np.ndarray:
    c2w = np.array(matrix, dtype=np.float32, copy=True)
    c2w = c2w[:, [1, 2, 0, 3]]
    c2w[:3, 1] *= -1.0
    c2w[:3, 3] /= translation_offset
    return c2w

def read_multicam_metadata(metadata_path: str | Path) -> list[dict[str, str]]:
    """Read the per-video MultiCamVideo inventory and validate its schema."""
    with Path(metadata_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError(f"Empty MultiCam metadata: {metadata_path}")
    return rows


def load_multicam_camera_pair(
    camera_path: str | Path,
    target_camera: str,
    source_camera: str,
    *,
    focal_mm: float,
    num_frames: int,
    translation_scale: float,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load target/source pixel-space K and absolute c2w camera trajectories."""
    with Path(camera_path).open("r", encoding="utf-8") as handle:
        camera_data = json.load(handle)

    trajectories = []
    for camera in (target_camera, source_camera):
        matrices = []
        for frame_index in range(num_frames):
            raw = parse_matrix(camera_data[f"frame{frame_index}"][camera])
            matrices.append(camera_matrix_to_c2w(raw.T, translation_scale))
        trajectories.append(torch.as_tensor(np.stack(matrices), dtype=torch.float32))

    # MultiCam setting names provide the physical focal length in millimeters.
    # 23.76 mm is the horizontal sensor width assumed by the dataset camera model;
    # resize-to-cover scales the square input to max(height, width), after which
    # the center crop places the principal point at the output image center.
    intrinsic = intrinsic_from_focal_mm(float(focal_mm), height, width)

    return torch.stack([intrinsic, intrinsic], dim=0), torch.stack(trajectories, dim=0)


class MultiCamTextVideoDataset(Dataset):
    """Load raw MultiCamVideo clips and shared scene captions for pre-encoding."""

    def __init__(
        self,
        base_path: str | Path,
        metadata_path: str | Path,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        base_model_tag: str = "",
    ) -> None:
        self.base_path = Path(base_path)
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.base_model_tag = base_model_tag
        self.frame_process = v2.Compose(
            [
                v2.ToTensor(),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        rows = read_multicam_metadata(metadata_path)
        self.records = [{"path": str(self.base_path / row["file_name"]), "text": row["text"]} for row in rows]
        self.valid_ids = []
        for index, record in tqdm(enumerate(self.records), total=len(self.records), desc="mapping MultiCam preencode ids"):
            cache_path = make_pth_path(record["path"], height, width, num_frames, base_model_tag)
            if not os.path.exists(cache_path):
                self.valid_ids.append(index)

    def crop_and_resize(self, image: Image.Image) -> Image.Image:
        """Apply resize-to-cover followed by the training center crop."""
        source_width, source_height = image.size
        scale = max(self.width / source_width, self.height / source_height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(source_height * scale), round(source_width * scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
        )
        return torchvision.transforms.functional.center_crop(image, [self.height, self.width])

    def load_video(self, file_path: str) -> torch.Tensor | None:
        """Decode the leading clip as normalized [C, T, H, W] RGB frames."""
        reader = imageio.get_reader(file_path)
        try:
            frame_count = reader.count_frames()
            if frame_count < self.num_frames:
                return None
            frames = []
            for frame_id in range(self.num_frames):
                frame = self.crop_and_resize(Image.fromarray(reader.get_data(frame_id)))
                frames.append(self.frame_process(frame))
        finally:
            reader.close()

        video = rearrange(torch.stack(frames, dim=0), "T C H W -> C T H W")
        return video

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one uncached video and its scene caption."""
        record = self.records[self.valid_ids[index]]
        try:
            video = self.load_video(record["path"])
        except Exception as exc:
            raise RuntimeError(f"Failed to decode MultiCam video: {record['path']}") from exc
        if video is None:
            raise ValueError(f"Not enough frames in MultiCam video: {record['path']}")
        return {"text": record["text"], "video": video, "path": record["path"]}

    def __len__(self) -> int:
        return len(self.valid_ids)


class MultiCamTensorDataset(Dataset):
    """Pair each indexed target with a random distinct source from the same scene.

    Output:
        latents:    [C, 2*T_latent, H_latent, W_latent], target then source.
        intrinsics: [2, 4], pixel-space [fx, fy, cx, cy].
        c2w_frames: [2, T_video, 4, 4], absolute target/source camera poses.

    Relative poses are intentionally not built here. Camera-control methods
    normalize the two absolute trajectories on their own temporal grids.
    """

    def __init__(
        self,
        base_path: str | Path,
        metadata_path: str | Path,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        translation_scale: float = 100.0,
        base_model_tag: str = "",
    ) -> None:
        self.base_path = Path(base_path)
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.translation_scale = translation_scale

        # First collect all cached camera views by scene. Views may only be paired within the same (camera setting, scene) group.
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        missing_cache = 0
        for row in tqdm(read_multicam_metadata(metadata_path), desc="mapping MultiCam videos"):
            video_path = self.base_path / row["file_name"]
            cache_path = Path(make_pth_path(str(video_path), height, width, num_frames, base_model_tag))
            if not cache_path.exists():
                missing_cache += 1
                continue
            stored: dict[str, Any] = dict(row)
            stored["cache_path"] = str(cache_path)
            stored["scene_key"] = (row["setting"], row["scene"])
            grouped[stored["scene_key"]].append(stored)

        # groups supports same-scene source-view sampling; rows is the flattened target-view index exposed through Dataset.__len__ and __getitem__.
        self.groups = {}
        self.rows = []
        skipped_scenes = 0
        for scene_key, rows in grouped.items():
            cameras = [row["camera"] for row in rows]
            camera_files = {row["camera_file"] for row in rows}
            focal_lengths = {row["focal_mm"] for row in rows}
            if len(rows) < 2:
                skipped_scenes += 1
                continue
            if len(cameras) != len(set(cameras)):
                raise ValueError(f"Duplicate camera rows in MultiCam scene {scene_key}: {cameras}")
            if len(camera_files) != 1 or len(focal_lengths) != 1:
                raise ValueError(f"Inconsistent camera metadata in MultiCam scene {scene_key}")
            self.groups[scene_key] = rows
            self.rows.extend(rows)

        if missing_cache:
            rank_zero_info(f"Skipped {missing_cache} MultiCam videos with missing tensor cache.")
        if skipped_scenes:
            rank_zero_info(f"Skipped {skipped_scenes} MultiCam scenes with fewer than two cached views.")
        rank_zero_info(f"{len(self.rows)} MultiCam targets across {len(self.groups)} scenes are available.")
        if not self.rows:
            raise ValueError(f"No trainable MultiCam scenes found for {metadata_path}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load an indexed target and uniformly sample another view as source."""
        last_error = None
        for offset in range(len(self.rows)):
            target = self.rows[(index + offset) % len(self.rows)]
            candidates = self.groups[target["scene_key"]]
            try:
                # Every cached view acts as a target. Select a different view from
                # the same scene uniformly as its conditioning source.
                source = target
                while source["camera"] == target["camera"]:
                    source = candidates[int(torch.randint(len(candidates), ()).item())]

                target_data = torch.load(target["cache_path"], weights_only=True, map_location="cpu")
                source_data = torch.load(source["cache_path"], weights_only=True, map_location="cpu")
                camera_path = self.base_path / target["camera_file"]
                intrinsics, c2w_frames = load_multicam_camera_pair(
                    camera_path,
                    target["camera"],
                    source["camera"],
                    focal_mm=float(target["focal_mm"]),
                    num_frames=self.num_frames,
                    translation_scale=self.translation_scale,
                    height=self.height,
                    width=self.width,
                )
                return {
                    "latents": torch.cat((target_data["latents"], source_data["latents"]), dim=1),
                    "prompt_emb": target_data["prompt_emb"],
                    "intrinsics": intrinsics,
                    "c2w_frames": c2w_frames,
                }
            except Exception as exc:
                last_error = exc
                print(f"Warning: failed to load MultiCam sample for {target['cache_path']}: {exc}; trying another sample.")
        raise RuntimeError(f"Failed to load any MultiCam pair after {len(self.rows)} attempts") from last_error

    def __len__(self) -> int:
        return len(self.rows)
