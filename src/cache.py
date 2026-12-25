"""Pre-encode raw videos into Wan tensor caches."""

from __future__ import annotations

import glob
import os
import sys
import argparse

if __package__ in (None, ""):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

import lightning as pl
import torch
from torch.utils.data import ConcatDataset, DataLoader

from diffsynth import ModelManager

if __package__ in (None, ""):
    from src.data import make_pth_path
    from src.data.syncmotion import SyncMotionTextVideoDataset
    from src.data.multicam import MultiCamTextVideoDataset
    from src.models.wan_video_swiftcam import WanVideoSwiftCamPipeline
else:
    from .data import make_pth_path
    from .data.syncmotion import SyncMotionTextVideoDataset
    from .data.multicam import MultiCamTextVideoDataset
    from .models.wan_video_swiftcam import WanVideoSwiftCamPipeline


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------

def resolve_model_path(path):
    if path is None:
        return None
    if "*" in path:
        matches = sorted(glob.glob(path))
        if not matches:
            raise FileNotFoundError(f"No files matched pattern: {path}")
        return matches if len(matches) > 1 else matches[0]
    if os.path.isfile(path):
        return path
    if "," in path:
        return path.split(",")
    return path


# -----------------------------------------------------------------------------
# Lightning cache writer
# -----------------------------------------------------------------------------

class CacheModule(pl.LightningModule):
    """Lightning module that writes prompt/video tensor caches during test()."""

    def __init__(
        self,
        text_encoder_path,
        vae_path,
        tiled=False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
        num_frames=81,
        height=480,
        width=832,
        base_model_tag="",
    ):
        super().__init__()
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        model_manager.load_model(resolve_model_path(text_encoder_path))
        model_manager.load_model(resolve_model_path(vae_path))

        # Cache generation shares SwiftCam's Wan prompt/VAE pipeline but never loads the DiT.
        self.pipe = WanVideoSwiftCamPipeline.from_model_manager(model_manager)
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.base_model_tag = base_model_tag
        self.tiler_kwargs = {
            "tiled": tiled,
            "tile_size": tile_size,
            "tile_stride": tile_stride,
        }

    def encode_batch(self, batch):
        text, video = batch["text"][0], batch["video"]
        self.pipe.device = self.device
        prompt_emb = self.pipe.encode_prompt(text)
        video = video.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        latents = self.pipe.encode_video(video, **self.tiler_kwargs)[0]
        if not torch.isfinite(latents).all() or not torch.isfinite(prompt_emb["context"]).all():
            raise ValueError(f"Non-finite tensor generated for {batch['path'][0]}")
        return {"latents": latents, "prompt_emb": prompt_emb}

    def test_step(self, batch, batch_idx):
        path = batch["path"][0]
        pth_path = make_pth_path(path, self.height, self.width, self.num_frames, self.base_model_tag)
        if os.path.exists(pth_path):
            print(f"File {pth_path} already exists, skipping.")
            return

        data = self.encode_batch(batch)

        tmp_path = f"{pth_path}.tmp.{os.getpid()}"
        torch.save(data, tmp_path)
        os.replace(tmp_path, pth_path)


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main(args):
    print(f"Loading datasets from: {args.dataset_path}")
    datasets = []
    for path in args.dataset_path:
        metadata_path = os.path.join(path, args.metadata_file_name)
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        if args.dataset_type == "multicam":
            dataset = MultiCamTextVideoDataset(
                base_path=path,
                metadata_path=metadata_path,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                base_model_tag=args.base_model_tag,
            )
        elif args.dataset_type == "syncmotion":
            dataset = SyncMotionTextVideoDataset(
                base_path=path,
                metadata_path=metadata_path,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                base_model_tag=args.base_model_tag,
            )
        else:
            raise ValueError(f"Unsupported dataset_type: {args.dataset_type}")

        if len(dataset) == 0:
            print(f"No uncached videos left in {metadata_path}; skipping.")
            continue
        datasets.append(dataset)

    if not datasets:
        print("No videos need pre-encoding; all matching cache files already exist.")
        return

    dataset = ConcatDataset(datasets)
    print(f"Successfully loaded {len(datasets)} datasets with a total of {len(dataset)} items.")

    loader_kwargs = {
        "batch_size": 1,
        "num_workers": args.dataloader_num_workers,
        "shuffle": False,
        "pin_memory": True,
    }
    if args.dataloader_num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 1
    dataloader = DataLoader(dataset, **loader_kwargs)

    model = CacheModule(
        text_encoder_path=args.text_encoder_path,
        vae_path=args.vae_path,
        tiled=args.tiled,
        tile_size=(args.tile_size_height, args.tile_size_width),
        tile_stride=(args.tile_stride_height, args.tile_stride_width),
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        base_model_tag=args.base_model_tag,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices="auto",
        logger=False,
        enable_checkpointing=False,
    )
    trainer.test(model, dataloader)


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-encode raw videos into Wan tensor caches")
    parser.add_argument("--dataset_path", nargs="+", type=str, required=True)
    parser.add_argument("--metadata_file_name", type=str, default="metadata.csv")
    parser.add_argument("--dataset_type", choices=["syncmotion", "multicam"], default="multicam")

    parser.add_argument("--text_encoder_path", type=str, required=True)
    parser.add_argument("--vae_path", type=str, required=True)
    parser.add_argument("--base_model_tag", type=str, default="")

    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--dataloader_num_workers", type=int, default=1)
    parser.add_argument("--tiled", default=False, action="store_true")
    parser.add_argument("--tile_size_height", type=int, default=34)
    parser.add_argument("--tile_size_width", type=int, default=34)
    parser.add_argument("--tile_stride_height", type=int, default=18)
    parser.add_argument("--tile_stride_width", type=int, default=16)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
