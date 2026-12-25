"""Manifest-based SyncMotion datasets for cache pre-encoding, training, and inference."""

from __future__ import annotations

import csv
import json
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
# SyncMotion raw-video, tensor-cache, and inference datasets
# -----------------------------------------------------------------------------

def read_metadata_rows(metadata_path: str | Path) -> list[dict[str, str]]:
    """Expand each manifest sample into all six directed cross-view pairs."""
    metadata_path = Path(metadata_path)
    dataset_root = metadata_path.parent
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        samples = [{key: (value or "").strip() for key, value in row.items()} for row in reader]

    def relative_path(value: str, sample_id: str, label: str) -> Path:
        path = Path(value.replace("\\", "/").strip("/"))
        if not str(path) or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe {label} for {sample_id}: {value!r}")
        return path

    rows = []
    seen_sample_ids = set()
    views = ("static", "main", "dynamic")
    for sample in samples:
        sample_id = sample["sample_id"]
        if not sample_id or sample_id in seen_sample_ids:
            raise ValueError(f"Missing or duplicate SyncMotion sample_id: {sample_id!r}")
        seen_sample_ids.add(sample_id)
        sample_dir = relative_path(sample["relative_path"], sample_id, "relative_path")
        caption_path = dataset_root / sample_dir / "caption.txt"
        if not caption_path.is_file():
            raise FileNotFoundError(f"Missing caption for {sample_id}: {caption_path}")
        text = caption_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty caption for {sample_id}: {caption_path}")

        videos = {view: relative_path(sample[f"{view}_video"], sample_id, f"{view}_video") for view in views}
        camera_file = sample_dir / "camera.json"
        for source_view in views:
            for target_view in views:
                if target_view == source_view:
                    continue
                rows.append({
                    "sample_id": sample_id,
                    "category": sample["category"],
                    "target_view": target_view,
                    "source_view": source_view,
                    "file_name": videos[target_view].as_posix(),
                    "source_file_name": videos[source_view].as_posix(),
                    "text": text,
                    "camera_file": camera_file.as_posix(),
                })
    if not rows:
        raise ValueError(f"No SyncMotion samples found in {metadata_path}")
    return rows


def adapt_intrinsics_to_target_size(
    intrinsics: list[float] | tuple[float, float, float, float],
    *,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> list[float]:
    """Adapt pixel-space [fx, fy, cx, cy] through resize-to-cover + center-crop."""
    if len(intrinsics) != 4:
        raise ValueError(f"Expected [fx, fy, cx, cy], got {intrinsics!r}")
    source_width = int(source_width)
    source_height = int(source_height)
    target_width = int(target_width)
    target_height = int(target_height)
    fx, fy, cx, cy = [float(value) for value in intrinsics]
    # Pixel-space intrinsics follow the same affine transform as image pixels.
    resize_scale = max(target_width / source_width, target_height / source_height)
    crop_left = (source_width * resize_scale - target_width) * 0.5
    crop_top = (source_height * resize_scale - target_height) * 0.5
    return [
        fx * resize_scale,
        fy * resize_scale,
        cx * resize_scale - crop_left,
        cy * resize_scale - crop_top,
    ]


def rfu_c2w_to_opencv_c2w(c2w_rfu: list[list[float]]) -> np.ndarray:
    """Convert camera axes from right, forward, up to OpenCV right, down, forward.

    The translation stays in the same world frame. Only the local camera basis
    is changed so later camera-control code receives the expected axes.
    """
    c2w = np.asarray(c2w_rfu, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError(f"Expected SyncMotion c2w shape [4,4], got {c2w.shape}")
    out = np.eye(4, dtype=np.float64)
    # c2w rotation columns are camera axes in world coordinates; right-side
    # basis conversion changes the local camera convention, not the world pose.
    S_RFU_TO_CV = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    out[:3, :3] = c2w[:3, :3] @ S_RFU_TO_CV.T
    out[:3, 3] = c2w[:3, 3]
    return out


def load_view_camera(
    camera_data: dict[str, Any],
    view: str,
    *,
    num_frames: int,
    translation_scale: float,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one SyncMotion view as ``intrinsics`` and a per-frame OpenCV c2w sequence."""
    frames = camera_data["views"][view]
    if len(frames) < num_frames:
        raise ValueError(f"SyncMotion camera view {view!r} has only {len(frames)} frames")
    if translation_scale == 0:
        raise ValueError("translation_scale must be non-zero")

    intrinsics = None
    c2ws = []
    # Runtime uses the first num_frames records and requires frame ids to be
    # contiguous so the camera sequence stays aligned with decoded video frames.
    for index in range(num_frames):
        frame = frames[index]
        if int(frame["frame"]) != index:
            raise ValueError(f"Non-contiguous SyncMotion camera frame for {view!r}: expected {index}, got {frame['frame']}")
        # The released annotation preserves per-frame intrinsics. The current
        # SwiftCam interface intentionally uses the first frame K for each view.
        if index == 0:
            intrinsics = frame["intrinsics"]

        # Convert axes first, then apply the dataset-level translation scale.
        c2w_cv = rfu_c2w_to_opencv_c2w(frame["c2w"])
        c2w_cv[:3, 3] /= float(translation_scale)
        c2ws.append(c2w_cv)

    # Camera JSON intrinsics belong to the original video size. Adapt them
    # through the same resize-to-cover + center-crop transform as the video.
    source_size = camera_data.get("size")
    source_width, source_height = int(source_size[0]), int(source_size[1])
    intrinsics = adapt_intrinsics_to_target_size(
        intrinsics,
        source_width=source_width,
        source_height=source_height,
        target_width=width,
        target_height=height,
    )
    return torch.as_tensor(intrinsics, dtype=torch.float32), torch.as_tensor(np.stack(c2ws), dtype=torch.float32)


def load_camera_pair(
    camera_path: str | Path,
    target_view: str,
    source_view: str,
    *,
    num_frames: int,
    translation_scale: float,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load target/source SyncMotion cameras in the branch order expected by training."""
    with Path(camera_path).open("r", encoding="utf-8") as handle:
        camera_data = json.load(handle)
    target_k, target_c2w = load_view_camera(
        camera_data,
        target_view,
        num_frames=num_frames,
        translation_scale=translation_scale,
        width=width,
        height=height,
    )
    # Keep the model-facing branch order consistent everywhere: target first,
    # source second. camera_control.py will build relative poses later.
    source_k, source_c2w = load_view_camera(
        camera_data,
        source_view,
        num_frames=num_frames,
        translation_scale=translation_scale,
        width=width,
        height=height,
    )
    return torch.stack([target_k, source_k], dim=0), torch.stack([target_c2w, source_c2w], dim=0)


class SyncMotionTextVideoDataset(Dataset):
    """Load unique SyncMotion videos from target/source metadata rows for cache pre-encoding."""

    def __init__(
        self,
        base_path: str | Path,
        metadata_path: str | Path,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        base_model_tag: str = "",
    ) -> None:
        """Create a pre-encoding dataset by deduplicating SyncMotion target/source videos."""
        self.base_path = Path(base_path)
        self.metadata_path = Path(metadata_path)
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

        rows = read_metadata_rows(self.metadata_path)
        # Metadata rows are target/source pairs, but cache pre-encoding should
        # encode each physical video only once.
        video_text: dict[str, str] = {}
        for row in rows:
            text = row["text"]
            for column in ("file_name", "source_file_name"):
                rel_path = row[column]
                if rel_path in video_text and video_text[rel_path] != text:
                    raise ValueError(f"Conflicting captions for SyncMotion video {rel_path!r}")
                video_text[rel_path] = text

        self.records = [
            {"path": str(self.base_path / rel_path), "text": text}
            for rel_path, text in sorted(video_text.items())
        ]
        self.valid_ids = []
        # Existing tensor caches are skipped so repeated cache runs can resume.
        for index, record in tqdm(
            enumerate(self.records),
            total=len(self.records),
            desc="mapping SyncMotion preencode ids",
        ):
            cache_path = Path(make_pth_path(record["path"], height, width, num_frames, base_model_tag))
            if not cache_path.exists():
                self.valid_ids.append(index)

    def crop_and_resize(self, image: Image.Image) -> Image.Image:
        """Apply resize-to-cover followed by the training center crop."""
        width, height = image.size
        scale = max(self.width / width, self.height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height * scale), round(width * scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
        )
        return torchvision.transforms.functional.center_crop(image, [self.height, self.width])

    def load_video(self, file_path: str) -> torch.Tensor:
        """Decode the first configured SyncMotion video frames into a normalized tensor."""
        reader = imageio.get_reader(file_path)
        try:
            frame_count = reader.count_frames()
            if frame_count < self.num_frames:
                raise ValueError(
                    f"Not enough frames in SyncMotion video: {file_path} "
                    f"({frame_count} < {self.num_frames})"
                )

            frames = []
            # Pre-encoding always consumes the leading clip segment so caches align
            # with camera JSON frame ids 0..num_frames-1.
            for frame_id in range(self.num_frames):
                frame = self.crop_and_resize(Image.fromarray(reader.get_data(frame_id)))
                frames.append(self.frame_process(frame))
        finally:
            reader.close()

        video = rearrange(torch.stack(frames, dim=0), "T C H W -> C T H W")
        return video

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one raw SyncMotion video sample for tensor-cache generation."""
        record = self.records[self.valid_ids[index]]
        try:
            video = self.load_video(record["path"])
        except Exception as exc:
            raise RuntimeError(f"Failed to load SyncMotion video {record['path']}: {exc}") from exc

        return {"text": record["text"], "video": video, "path": record["path"]}

    def __len__(self) -> int:
        """Return the number of videos that still need tensor-cache files."""
        return len(self.valid_ids)


class SyncMotionTensorDataset(Dataset):
    """Load SyncMotion target/source tensor caches and preprocessed camera JSON for training."""

    def __init__(
        self,
        base_path: str | Path,
        metadata_path: str | Path,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        base_model_tag: str = "",
        translation_scale: float = 10.0,
    ) -> None:
        """Create a training dataset over SyncMotion target/source tensor-cache pairs."""
        self.base_path = Path(base_path)
        self.metadata_path = Path(metadata_path)
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.base_model_tag = base_model_tag
        self.translation_scale = translation_scale

        all_rows = read_metadata_rows(self.metadata_path)
        # Each manifest sample expands to all six directed cross-view pairs.
        # Camera JSON stores pixel intrinsics and unnormalized world-space c2w.
        self.rows = []
        missing_target = 0
        missing_source = 0
        # Keep only rows whose target and source videos have already been
        # pre-encoded into tensor caches.
        for row in tqdm(all_rows, desc="mapping SyncMotion train pairs"):
            target_video = self.base_path / row["file_name"]
            source_video = self.base_path / row["source_file_name"]
            target_cache = Path(make_pth_path(str(target_video), height, width, num_frames, base_model_tag))
            source_cache = Path(make_pth_path(str(source_video), height, width, num_frames, base_model_tag))
            if not target_cache.exists():
                missing_target += 1
                continue
            if not source_cache.exists():
                missing_source += 1
                continue
            stored = dict(row)
            stored["target_cache"] = str(target_cache)
            stored["source_cache"] = str(source_cache)
            self.rows.append(stored)

        if missing_target:
            rank_zero_info(f"Skipped {missing_target} SyncMotion rows with missing target cache.")
        if missing_source:
            rank_zero_info(f"Skipped {missing_source} SyncMotion rows with missing source cache.")
        if not self.rows:
            raise ValueError(f"No trainable SyncMotion tensor-cache pairs found for {self.metadata_path}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one SyncMotion training pair with caches and target/source cameras."""
        last_error = None
        for offset in range(len(self.rows)):
            row = self.rows[(index + offset) % len(self.rows)]
            try:
                # Cache files hold Wan latents and prompt embeddings. Camera
                # JSON stays separate so camera settings can be changed cheaply.
                data_target = torch.load(row["target_cache"], weights_only=True, map_location="cpu")
                data_source = torch.load(row["source_cache"], weights_only=True, map_location="cpu")
                intrinsics, c2w_frames = load_camera_pair(
                    self.base_path / row["camera_file"],
                    row["target_view"],
                    row["source_view"],
                    num_frames=self.num_frames,
                    translation_scale=self.translation_scale,
                    width=self.width,
                    height=self.height,
                )
                return {
                    "latents": torch.cat((data_target["latents"], data_source["latents"]), dim=1),
                    "prompt_emb": data_target["prompt_emb"],
                    "intrinsics": intrinsics,
                    "c2w_frames": c2w_frames,
                }
            except Exception as exc:
                last_error = exc
                print(
                    f"[Warning] Skipping invalid SyncMotion pair "
                    f"{row['sample_id']}/{row['target_view']}: {exc}"
                )
        raise RuntimeError(f"Failed to load any valid SyncMotion training sample after {len(self.rows)} attempts") from last_error

    def __len__(self) -> int:
        """Return the number of trainable SyncMotion target/source pairs."""
        return len(self.rows)
