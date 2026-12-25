"""Run the bundled examples, or select one input with --video or --sample."""

import argparse
import json
import os
import sys
from contextlib import chdir, nullcontext
from datetime import datetime
from functools import partial
from pathlib import Path

from .data.inputs import resolve_camera

ROOT = Path(__file__).resolve().parents[1]
CAUSAL = ROOT / "causal_forcing_distill"


def parse_requests(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--streaming", action="store_true", help="Use the causal model. See --streaming --help")
    parser.add_argument("--example", nargs=2, action="append", metavar=("SAMPLE", "CAMERA"),
                        help="Default sample name and camera path relative to sample_data (repeatable)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", type=Path, help="Folder with video.mp4 and caption.txt")
    source.add_argument("--video", type=Path, help="Source video to use with --prompt or --prompt-file")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", help="Caption describing the source video")
    prompt.add_argument("--prompt-file", "--prompt_file", type=Path)
    parser.add_argument("--camera", type=Path, help="Camera path or SyncMotion calibration JSON")
    parser.add_argument("--checkpoint", type=Path, help="Override the adapter for the selected model")
    parser.add_argument("--output", type=Path, help="Output MP4, defaults to a timestamped directory")
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs without weights or CUDA")
    parser.add_argument("--fps", type=int, help="Output FPS, defaults to the source video or SyncMotion metadata rate")
    parser.add_argument("--seed", type=int, default=0)

    camera = parser.add_argument_group("camera control")
    camera.add_argument("--target", help="Trajectory key for a multi-target camera pack")
    camera.add_argument("--source-view", "--source_view", help="SyncMotion source view (main)")
    camera.add_argument("--target-view", "--target_view", help="SyncMotion target view (dynamic)")
    camera.add_argument(
        "--estimate-intrinsics", action="store_true",
        help="Estimate intrinsics from the first frame (pip install git+https://github.com/cvg/GeoCalib.git)",
    )
    camera.add_argument("--translation-scale", type=float, help="Translation divisor for unscaled poses")

    if "--streaming" in argv:
        model = parser.add_argument_group("streaming model")
        model.add_argument("--config", type=Path, default=CAUSAL / "configs/swiftcam_stage3_dmd_chunkwise.yaml")
        model.add_argument("--causal-checkpoint", type=Path, default=CAUSAL / "checkpoints/chunkwise/causal_forcing.pt")
        model.add_argument("--swiftcam-checkpoint", type=Path, help="Initialize from a bidirectional adapter")
        model.add_argument("--use-ema", action="store_true")
        model.add_argument("--save-latents", action="store_true")
    else:
        model = parser.add_argument_group("bidirectional model")
        model.add_argument("--model-root", type=Path, default=ROOT / "models/pretrained/Wan-AI/Wan2.1-T2V-1.3B")
        model.add_argument("--steps", dest="num_inference_steps", type=int, default=20)
        model.add_argument("--cfg-scale", type=float, default=5)
        model.add_argument("--quality", type=int, default=5)
        model.add_argument("--camera-injection", choices=["none", "pose_mlp", "control_adapter"], default="none")
        model.add_argument("--rope-type", default="fbank_patch_prope")
        model.add_argument("--camera-reference-mode", choices=["per_frame", "source_first_frame"], default="per_frame")
        model.add_argument("--fbank-pairs", type=int, default=16)
        model.add_argument("--fbank-apply-vo", action=argparse.BooleanOptionalAction, default=True)
        model.add_argument("--control-adapter-add-tokens", action=argparse.BooleanOptionalAction, default=False)
        parser.set_defaults(translation_scale=10)

    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)

    args = parser.parse_args(argv)
    if args.streaming:
        if args.num_frames != 81:
            parser.error("The released streaming model uses 81 input frames")
        if args.swiftcam_checkpoint and args.checkpoint:
            parser.error("Choose either --swiftcam-checkpoint or --checkpoint")
        if not args.swiftcam_checkpoint:
            args.checkpoint = args.checkpoint or ROOT / "models/SwiftCam/swiftcam-causal-4step.pt"
    else:
        args.checkpoint = args.checkpoint or ROOT / "models/SwiftCam/swiftcam.ckpt"
        if args.num_inference_steps < 1:
            parser.error("--steps must be positive")
    if args.num_frames < 1 or args.num_frames % 4 != 1:
        parser.error("Wan requires 4n + 1 frames")
    if args.fps is not None and args.fps < 1:
        parser.error("--fps must be positive")
    mode = "streaming" if args.streaming else "bidirectional"
    folder = ROOT / "output" / mode / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    single_input = (args.video, args.sample, args.camera, args.output, args.prompt, args.prompt_file,
                    args.target, args.source_view, args.target_view, args.estimate_intrinsics)
    examples = vars(args).pop("example")
    if not examples or any(single_input):
        args.camera = args.camera or ROOT / "sample_data/cameras/arc_right.json"
        if args.video is None:
            args.sample = args.sample or ROOT / "sample_data/videos/motor"
        return [prepare_input(args, parser, folder)]

    requests = []
    data = ROOT / "sample_data"
    for name, camera_path in examples:
        item = argparse.Namespace(**vars(args))
        item.sample = data / "videos" / name
        item.camera = data / camera_path
        requests.append(prepare_input(item, parser, folder))
    return requests


def prepare_input(args, parser, folder):
    if args.sample is not None:
        args.video = args.sample / "video.mp4"
        if args.prompt is None and args.prompt_file is None:
            args.prompt_file = args.sample / "caption.txt"
    if not args.video.is_file():
        parser.error(f"Missing source video: {args.video}")
    if args.prompt_file:
        if not args.prompt_file.is_file():
            parser.error(f"Missing caption: {args.prompt_file}")
        args.prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    elif args.prompt is None:
        parser.error("Provide --prompt or --prompt-file for your video")
    try:
        args.camera_format = resolve_camera(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))

    if args.output is None:
        name = args.sample.resolve().name if args.sample else args.video.stem
        args.output = folder / f"{name}_{args.camera.stem}.mp4"
    if args.output.suffix.lower() != ".mp4" or args.output.resolve() == args.video.resolve():
        parser.error("Choose an output .mp4 distinct from the source")
    return args


def load_bidirectional(args):
    import torch
    from diffsynth import ModelManager
    from .camera.control import CameraControlConfig, configure_dit
    from .models.wan_video_swiftcam import WanVideoSwiftCamPipeline

    dit_path = os.path.join(args.model_root, "diffusion_pytorch_model.safetensors")
    vae_name = "Wan2.1_VAE.pth"
    text_encoder_path = os.path.join(args.model_root, "models_t5_umt5-xxl-enc-bf16.pth")
    vae_path = os.path.join(args.model_root, vae_name)

    model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    model_manager.load_model(dit_path, state_dict_dtype=torch.bfloat16)
    model_manager.load_model(text_encoder_path)
    model_manager.load_model(vae_path)

    # Build the SwiftCam pipeline only after the requested Wan2.1 backbone is loaded.
    pipe = WanVideoSwiftCamPipeline.from_model_manager(model_manager, device="cuda")
    if pipe.dit is None:
        raise FileNotFoundError(f"Failed to load Wan DiT from model_root: {args.model_root}")
    control = CameraControlConfig(
        camera_injection=args.camera_injection, rope_type=args.rope_type,
        camera_reference_mode=args.camera_reference_mode,
        control_adapter_add_tokens=args.control_adapter_add_tokens,
        fbank_pairs=args.fbank_pairs, fbank_apply_vo=args.fbank_apply_vo,
    )
    configure_dit(pipe.dit, control)

    pipe.load_checkpoint(str(args.checkpoint))
    pipe.to(dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.eval()
    return partial(run_bidirectional, pipe)


def run_bidirectional(pipe, args, video, intrinsics, poses):
    from diffsynth import save_video

    result = pipe(
        prompt=args.prompt, source_video=video.unsqueeze(0),
        intrinsics=intrinsics.unsqueeze(0), c2w_frames=poses.unsqueeze(0),
        cfg_scale=args.cfg_scale, num_inference_steps=args.num_inference_steps,
        seed=args.seed, tiled=False, num_frames=args.num_frames, height=args.height, width=args.width,
    )
    save_video(result, str(args.output), fps=args.fps, quality=args.quality, ffmpeg_params=["-threads", "1"])


def run_video(args, generate, config):
    from .data.generic import load_input

    if args.streaming and args.translation_scale is None:
        args.translation_scale = float(config.get("translation_scale", 10))
    video, intrinsics, poses = load_input(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generate(args, video, intrinsics, poses)

    record = dict(vars(args), intrinsics=intrinsics.tolist())
    if args.streaming:
        record["streaming_settings"] = {
            name: list(config[name]) if name == "denoising_step_list" else config[name]
            for name in ("denoising_step_list", "sampling_steps", "rope_type",
                         "camera_reference_mode", "fbank_pairs", "fbank_apply_vo") if name in config
        }
    args.output.with_suffix(".run.json").write_text(json.dumps(record, indent=2, default=str) + "\n")


def main(argv=None):
    requests = parse_requests(argv)
    first = requests[0]
    if first.dry_run:
        rows = [vars(item) for item in requests]
        print(json.dumps(rows[0] if len(rows) == 1 else rows, indent=2, default=str))
        return

    adapter = first.swiftcam_checkpoint if first.streaming and first.swiftcam_checkpoint else first.checkpoint
    if not adapter.is_file():
        raise FileNotFoundError(f"Missing SwiftCam adapter: {adapter}. See Setup in README.md.")

    if first.streaming:
        # Resolve user paths before entering the upstream Causal Forcing directory.
        for item in requests:
            for name, value in vars(item).items():
                if isinstance(value, Path):
                    setattr(item, name, value.absolute())
        sys.path.insert(0, str(CAUSAL))

    with chdir(CAUSAL) if first.streaming else nullcontext():
        if first.streaming:
            from inference_swiftcam import load_config, load_streaming

            config = load_config(first)
            generate = load_streaming(first, config)
        else:
            config = None
            generate = load_bidirectional(first)

        for index, item in enumerate(requests, 1):
            print(f"[{index}/{len(requests)}] {item.video.parent.name}/{item.video.name} -> {item.output}", flush=True)
            run_video(item, generate, config)


if __name__ == "__main__":
    main()
