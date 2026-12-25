"""Dataset factory shared by SwiftCam Stage-1 and Stage-3 distillation."""

from __future__ import annotations

import os
from collections.abc import Iterable

import torch.distributed as dist
from torch.utils.data import ConcatDataset, Dataset


def _rank_zero_print(message: str) -> None:
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(message, flush=True)


def _dataset_specs(config) -> list:
    """Return explicit dataset specs or a legacy single-dataset fallback."""

    specs = getattr(config, "datasets", None)
    if specs:
        return list(specs)

    data_path = getattr(config, "data_path", None)
    if data_path is None:
        raise ValueError("SwiftCam dataset config requires `datasets` or `data_path`")
    if isinstance(data_path, str):
        paths = [data_path]
    elif isinstance(data_path, Iterable):
        paths = list(data_path)
    else:
        paths = [data_path]
    return [
        {
            "data_path": path,
            "metadata_file_name": config.metadata_file_name,
        }
        for path in paths
    ]


def _get(spec, name: str, default):
    if isinstance(spec, dict):
        return spec.get(name, default)
    return getattr(spec, name, default)


def build_swiftcam_tensor_dataset(config) -> Dataset:
    """Build one or more SyncMotion tensor-cache datasets.

    SyncMotion human and vehicle roots share ``SyncMotionTensorDataset``.  Multiple entries
    are concatenated, so the default sampling ratio follows the number of
    valid metadata rows.  An integer ``repeat`` on a dataset spec can increase
    its contribution without duplicating cache files.
    """

    dataset_type = str(getattr(config, "dataset_type", "syncmotion")).lower()
    specs = _dataset_specs(config)
    datasets: list[Dataset] = []
    summaries = []

    for index, spec in enumerate(specs):
        data_path = str(_get(spec, "data_path", ""))
        metadata_file_name = str(
            _get(spec, "metadata_file_name", config.metadata_file_name)
        )
        repeat = int(_get(spec, "repeat", 1))
        if not data_path:
            raise ValueError(f"Dataset spec {index} has an empty data_path")
        if repeat < 1:
            raise ValueError(f"Dataset spec {index} repeat must be >= 1, got {repeat}")
        metadata_path = os.path.join(data_path, metadata_file_name)

        common_kwargs = {
            "base_path": data_path,
            "metadata_path": metadata_path,
            "num_frames": int(config.num_frames),
            "height": int(config.height),
            "width": int(config.width),
            "translation_scale": float(
                _get(spec, "translation_scale", config.translation_scale)
            ),
            "base_model_tag": str(
                _get(spec, "base_model_tag", config.base_model_tag)
            ),
        }
        if dataset_type != "syncmotion":
            raise ValueError(f"Unsupported dataset_type={dataset_type!r}; expected 'syncmotion'")
        from src.data.syncmotion import SyncMotionTensorDataset

        dataset = SyncMotionTensorDataset(**common_kwargs)

        datasets.extend([dataset] * repeat)
        summaries.append(
            f"#{index} root={data_path} metadata={metadata_file_name} "
            f"rows={len(dataset)} repeat={repeat}"
        )

    if not datasets:
        raise ValueError("No SwiftCam tensor datasets were constructed")
    combined: Dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    _rank_zero_print(
        f"[SwiftCam data] type={dataset_type} combined_rows={len(combined)}; "
        + "; ".join(summaries)
    )
    return combined
