#!/usr/bin/env python3
"""Generate one shared Qwen-VL caption for each MultiCamVideo scene."""

from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm


SPLIT = "train"
CAPTION_CAMERA = "cam01"
CAPTION_FILE_NAME = "caption.txt"


def clean_caption(caption: str) -> str:
    """Normalize Qwen-VL output into a concise camera-agnostic caption."""
    caption = caption.strip()
    for pattern in (
        r"^\s*in this video[,\s:]*",
        r"^\s*this video shows[,\s:]*",
        r"^\s*the video shows[,\s:]*",
        r"^\s*this clip shows[,\s:]*",
        r"^\s*the clip shows[,\s:]*",
        r"^\s*we can see[,\s:]*",
    ):
        caption = re.sub(pattern, "", caption, flags=re.IGNORECASE)

    for pattern in (
        r"\bcamera\b",
        r"\bshot\b",
        r"\bangle\b",
        r"\bview\b",
        r"\bperspective\b",
        r"\bframe\b",
        r"\bon screen\b",
        r"\bappears to be\b",
        r"\bappears\b",
        r"\bseems\b",
        r"\blikely\b",
        r"\bprobably\b",
        r"\bpossibly\b",
        r"\bperhaps\b",
        r"\batmosphere\b",
        r"\bmood\b",
    ):
        caption = re.sub(pattern, "", caption, flags=re.IGNORECASE)

    caption = re.sub(r"\s+", " ", caption)
    caption = re.sub(r"\s+([,.;:!?])", r"\1", caption)
    caption = re.sub(r"([,.;:!?]){2,}", r"\1", caption).strip(" ,.;:")
    if not caption:
        return ""
    if not caption.lower().startswith(("a ", "an ")):
        caption = "A " + caption[:1].lower() + caption[1:]
    caption = caption[0].upper() + caption[1:]
    words = caption.split()
    if len(words) > 100:
        caption = " ".join(words[:100]).rstrip(",;:") + "."
    if caption[-1] not in ".!?":
        caption += "."
    return caption


@dataclass(frozen=True)
class QwenCaptionConfig:
    model_path: str | None = None
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    cuda_device: int = 0
    fps: float = 2.0
    max_pixels: int = 480 * 832
    max_new_tokens: int = 200


class QwenCaptioner:
    """Load Qwen2.5-VL once and caption complete MultiCamVideo clips."""

    PROMPT = """Write one factual English caption for this video.

Requirements:
- Start directly with "A"
- Write 2 to 4 sentences in one single paragraph
- First describe the main subject and what it is doing
- Then describe visible appearance details such as clothing, color, size, or shape
- Then describe the surrounding environment and important background objects
- Mention weather or time of day only if clearly visible
- Do not mention the camera, viewpoint, framing, or visual perspective
- Do not use uncertain words like "appears", "seems", "likely", or "possibly"
- Do not describe mood or atmosphere
"""

    def __init__(self, config: QwenCaptionConfig) -> None:
        self.config = config
        model_id = config.model_path or config.model_name
        try:
            import torch
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Install the Qwen caption dependencies listed in the root README."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen caption generation requires CUDA")
        torch.cuda.set_device(config.cuda_device)
        self.process_vision_info = process_vision_info
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map={"": config.cuda_device},
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)

    def generate(self, video_path: Path) -> str:
        """Caption one full clip at low sampling FPS."""
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": str(video_path),
                        "max_pixels": self.config.max_pixels,
                        "fps": self.config.fps,
                    },
                    {"type": "text", "text": self.PROMPT},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = self.process_vision_info(messages, return_video_kwargs=True)
        if isinstance(video_kwargs, dict) and isinstance(video_kwargs.get("fps"), (list, tuple)):
            video_kwargs["fps"] = float(video_kwargs["fps"][0])
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        ).to(self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False)
        output_ids = [output[len(input_ids):] for input_ids, output in zip(inputs.input_ids, output_ids)]
        caption = self.processor.batch_decode(output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
        return clean_caption(caption)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MultiCamVideo scene captions with Qwen2.5-VL")
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--qwen_model_path", default=None)
    parser.add_argument("--cuda_devices", default=None, help="Comma-separated physical CUDA ids assigned to ranks, e.g. 0,2,4,6. Default: LOCAL_RANK.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit_scenes", type=int, default=None)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.cuda_devices:
        cuda_devices = [int(device.strip()) for device in args.cuda_devices.split(",") if device.strip()]
        if world_size > len(cuda_devices):
            raise ValueError(f"WORLD_SIZE={world_size} exceeds --cuda_devices={cuda_devices}")
        cuda_device = cuda_devices[local_rank]
    else:
        cuda_device = local_rank

    train_root = args.dataset_root.resolve() / SPLIT
    scene_dirs = sorted(
        scene_dir
        for setting_dir in sorted(train_root.glob("f*_aperture*"))
        for scene_dir in sorted(setting_dir.glob("scene*"))
        if scene_dir.is_dir()
    )
    if args.limit_scenes is not None:
        scene_dirs = scene_dirs[: args.limit_scenes]
    if not scene_dirs:
        raise ValueError(f"No MultiCamVideo scenes found under {train_root}")

    total_scenes = len(scene_dirs)
    scene_dirs = scene_dirs[local_rank::world_size]
    pending = []
    for scene_dir in scene_dirs:
        caption_path = scene_dir / CAPTION_FILE_NAME
        if args.overwrite or not caption_path.exists() or not caption_path.read_text(encoding="utf-8").strip():
            pending.append(scene_dir)
    captioner = (
        QwenCaptioner(QwenCaptionConfig(model_path=args.qwen_model_path, cuda_device=cuda_device))
        if pending
        else None
    )
    for scene_dir in tqdm(
        scene_dirs,
        desc=f"caption MultiCamVideo rank {local_rank}",
        disable=world_size > 1 and local_rank != 0,
    ):
        caption_path = scene_dir / CAPTION_FILE_NAME
        if caption_path.exists() and not args.overwrite and caption_path.read_text(encoding="utf-8").strip():
            continue
        video_path = scene_dir / "videos" / f"{CAPTION_CAMERA}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(f"Caption video not found: {video_path}")
        caption = captioner.generate(video_path)
        if not caption:
            raise RuntimeError(f"Qwen returned an empty caption for {video_path}")
        caption_path.write_text(caption + "\n", encoding="utf-8")

    print(
        f"Rank {local_rank}/{world_size}: cuda={cuda_device}, "
        f"assigned={len(scene_dirs)}/{total_scenes}, generated={len(pending)}"
    )


if __name__ == "__main__":
    main()
