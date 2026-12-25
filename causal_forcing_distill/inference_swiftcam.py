"""Streaming backend for the shared SwiftCam inference entry point."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from einops import rearrange
from omegaconf import OmegaConf
from torchvision.io import write_video

from swiftcam_adapter import attach_swiftcam_adapter, initialize_swiftcam_adapter_modules
from utils.misc import set_seed


def load_causal_checkpoint(pipeline, path: str, use_ema: bool) -> None:
    state = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    key = "generator_ema" if use_ema else "generator"
    # FSDP checkpoints may wrap the Wan module. Normalize before loading so
    # a wrong backbone cannot silently leave a subset of layers initialized.
    weights = {}
    for name, value in state[key].items():
        name = name.replace("model._fsdp_wrapped_module.", "model.", 1)
        if name in weights:
            raise ValueError(f"Duplicate generator parameter: {name}")
        weights[name] = value
    pipeline.generator.load_state_dict(weights, strict=True)


def load_trained_adapter(model, path: str) -> dict[str, int]:
    """Overlay and exactly verify an adapter-only training checkpoint."""

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if "generator_adapter" not in checkpoint:
        raise KeyError(f"Missing generator_adapter in {path}")

    adapter_state = {}
    for name, tensor in checkpoint["generator_adapter"].items():
        if name.startswith("model."):
            name = name[len("model.") :]
        if name.startswith("_fsdp_wrapped_module.model."):
            name = name[len("_fsdp_wrapped_module.model.") :]
        if name in adapter_state:
            raise ValueError(f"Duplicate adapter parameter: {name}")
        adapter_state[name] = tensor

    expected = {
        name
        for name in model.state_dict()
        if name.startswith("blocks.")
        and "frame_wise_attn." in name
    }
    if not expected or set(adapter_state) != expected:
        raise RuntimeError(
            "Trained adapter key mismatch: "
            f"missing={sorted(expected - set(adapter_state))[:20]}, "
            f"unexpected={sorted(set(adapter_state) - expected)[:20]}"
        )

    incompatible = model.load_state_dict(adapter_state, strict=False)
    adapter_missing = [name for name in incompatible.missing_keys if name in expected]
    if adapter_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Trained adapter load failed: "
            f"missing={adapter_missing[:20]}, "
            f"unexpected={incompatible.unexpected_keys[:20]}"
        )

    loaded = model.state_dict()
    mismatched = [
        name
        for name in expected
        if not torch.equal(loaded[name].detach().cpu(), adapter_state[name])
    ]
    if mismatched:
        raise RuntimeError(f"Trained adapter verification failed: {mismatched[:20]}")

    return {
        "step": int(
            checkpoint.get("step", checkpoint.get("metadata", {}).get("step", -1))
        ),
        "tensors": len(expected),
        "parameters": sum(adapter_state[name].numel() for name in expected),
    }


def load_config(args):
    base = Path(__file__).resolve().parent / "configs/default_config.yaml"
    return OmegaConf.merge(OmegaConf.load(base), OmegaConf.load(args.config))


@torch.no_grad()
def load_streaming(args, config):
    if not torch.cuda.is_available():
        raise RuntimeError("Causal inference requires a CUDA-enabled PyTorch installation and GPU.")
    from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline

    set_seed(args.seed)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    swiftcam_repo = str(Path(__file__).resolve().parents[1])
    rope_type = str(getattr(config, "rope_type", "fbank_patch_prope"))
    fbank_pairs = int(getattr(config, "fbank_pairs", 16))
    fbank_apply_vo = bool(getattr(config, "fbank_apply_vo", True))
    if hasattr(config, "denoising_step_list"):
        pipeline = CausalInferencePipeline(config, device=device)
    else:
        pipeline = CausalDiffusionInferencePipeline(config, device=device)
    load_causal_checkpoint(pipeline, args.causal_checkpoint, args.use_ema)
    if args.checkpoint:
        initialize_swiftcam_adapter_modules(
            pipeline.generator.model,
            swiftcam_repo,
            rope_type=rope_type,
            fbank_pairs=fbank_pairs,
            fbank_apply_vo=fbank_apply_vo,
        )
        trained_stats = load_trained_adapter(
            pipeline.generator.model,
            args.checkpoint,
        )
        print(
            "[Info] Overlaid trained SwiftCam adapter and verified exact: "
            f"{trained_stats}, path={args.checkpoint}"
        )
    else:
        stats = attach_swiftcam_adapter(
            pipeline.generator.model,
            args.swiftcam_checkpoint,
            swiftcam_repo,
            rope_type=rope_type,
            fbank_pairs=fbank_pairs,
            fbank_apply_vo=fbank_apply_vo,
        )
        print(f"[Info] Loaded SwiftCam adapter: {stats}")

    pipeline = pipeline.to(dtype=torch.bfloat16)
    pipeline.text_encoder.to(device=device)
    pipeline.generator.to(device=device)
    pipeline.vae.to(device=device)

    from src.camera.control import CameraControlConfig

    camera_config = CameraControlConfig(
        camera_injection="none",
        rope_type=rope_type,
        camera_reference_mode=str(getattr(config, "camera_reference_mode", "per_frame")),
        fbank_pairs=fbank_pairs,
        fbank_apply_vo=fbank_apply_vo,
    )
    return partial(run_streaming, pipeline, camera_config)


@torch.no_grad()
def run_streaming(pipeline, camera_config, args, source, intrinsics, c2w_frames):
    from src.camera.control import prepare_camera_control_inputs

    device = torch.device("cuda:0")
    set_seed(args.seed)
    source_pixels = source.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
    source_latent = pipeline.vae.encode_to_latent(source_pixels).to(dtype=torch.bfloat16)
    latent_frames, latent_height, latent_width = source_latent.shape[1], source_latent.shape[3], source_latent.shape[4]

    prepared = prepare_camera_control_inputs(
        intrinsics.unsqueeze(0),
        c2w_frames.unsqueeze(0),
        camera_config,
        image_height=args.height,
        image_width=args.width,
        device=device,
        dtype=torch.bfloat16,
        latent_shape=(latent_frames, latent_height, latent_width),
        patch_size=tuple(pipeline.generator.model.patch_size),
    )
    swiftcam_control = {
        name: value.to(device=device, dtype=torch.bfloat16) if torch.is_tensor(value) else value
        for name, value in prepared["control_camera_dit_input"].items()
    }

    noise = torch.randn(
        [1, latent_frames, 16, latent_height, latent_width],
        device=device,
        dtype=torch.bfloat16,
    )
    video, latents = pipeline.inference(
        noise=noise,
        text_prompts=[args.prompt],
        return_latents=True,
        source_latent=source_latent,
        swiftcam_control=swiftcam_control,
    )

    output = (255.0 * rearrange(video[0], "t c h w -> t h w c").cpu()).to(torch.uint8)
    write_video(str(args.output), output, fps=args.fps)
    if args.save_latents:
        torch.save(latents.cpu(), args.output.with_suffix(".pt"))
    pipeline.vae.model.clear_cache()
