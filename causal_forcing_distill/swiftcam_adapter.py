"""Attach a trained SwiftCam cross-view adapter to Causal Forcing's Wan backbone."""

from __future__ import annotations

import os
import sys

import torch


def load_stage1_base_checkpoint(generator, checkpoint_path: str) -> int:
    """Strictly load the causal Stage-1 base before adding SwiftCam modules."""

    # The released checkpoints are multi-GB ZIP archives.  Mapping their
    # storages lets local ranks share the host page cache instead of eagerly
    # reading four independent copies from the mounted project disk.
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    print(
        f"[Startup rank={os.environ.get('RANK', '?')}] causal checkpoint "
        "archive mapped; applying tensors to the generator...",
        flush=True,
    )
    if "generator" in state_dict:
        state_dict = state_dict["generator"]
    elif "model" in state_dict:
        state_dict = state_dict["model"]
    elif "generator_ema" in state_dict:
        state_dict = state_dict["generator_ema"]

    fixed = {}
    for name, tensor in state_dict.items():
        if name.startswith("model._fsdp_wrapped_module."):
            name = name.replace("model._fsdp_wrapped_module.", "model.", 1)
        fixed[name] = tensor

    # No SwiftCam layers exist yet, so the official Stage-1 checkpoint must be
    # an exact match rather than relying on an adapter-only missing-key load.
    generator.load_state_dict(fixed, strict=True)
    return len(fixed)


def initialize_swiftcam_adapter_modules(
    model,
    swiftcam_repo: str,
    *,
    rope_type: str = "fbank_patch_prope",
    fbank_pairs: int = 16,
    fbank_apply_vo: bool = True,
) -> None:
    """Create the SwiftCam cross-view modules without loading any weights."""

    swiftcam_repo = os.path.abspath(swiftcam_repo)
    if swiftcam_repo not in sys.path:
        sys.path.insert(0, swiftcam_repo)

    from src.camera.control import FrameWiseAttention

    for block in model.blocks:
        block.frame_wise_attn = FrameWiseAttention(
            block.dim,
            block.num_heads,
            eps=block.eps,
            rope_type=rope_type,
            fbank_pairs=fbank_pairs,
            fbank_apply_vo=fbank_apply_vo,
        )
        block.frame_wise_attn.load_state_dict(
            block.self_attn.state_dict(), strict=False
        )


def _load_checkpoint_state(checkpoint_path: str) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    if isinstance(checkpoint, dict):
        for key in ("generator_adapter", "adapter", "state_dict", "model", "generator"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                checkpoint = candidate
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Expected a state dict in {checkpoint_path}, got {type(checkpoint)!r}"
        )
    return {
        str(name): tensor
        for name, tensor in checkpoint.items()
        if torch.is_tensor(tensor)
    }


def _normalize_swiftcam_state(
    state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    normalized = {}
    for raw_name, tensor in state.items():
        block_offset = raw_name.find("blocks.")
        name = raw_name[block_offset:] if block_offset >= 0 else raw_name
        if ".frame_wise_attn." not in f".{name}.":
            continue
        if name in normalized:
            raise RuntimeError(f"Duplicate SwiftCam checkpoint key after normalization: {name}")
        normalized[name] = tensor
    if not normalized:
        raise RuntimeError("Checkpoint contains no frame_wise_attn parameters")
    return normalized


def _load_swiftcam_state(
    model,
    checkpoint_path: str,
    *,
    scale: float = 1.0,
) -> dict[str, int | str]:
    state = _normalize_swiftcam_state(_load_checkpoint_state(checkpoint_path))
    is_lora = any(".lora_A." in name or ".lora_B." in name for name in state)

    if is_lora:
        if not all(".lora_A." in name or ".lora_B." in name for name in state):
            raise RuntimeError("SwiftCam checkpoint mixes LoRA and dense adapter tensors")
        from diffsynth.models.lora import GeneralLoRAFromPeft

        loader = GeneralLoRAFromPeft()
        if loader.match(model, state) is None:
            raise ValueError(
                f"SwiftCam LoRA checkpoint does not match the configured model: "
                f"{checkpoint_path}"
            )
        loader.load(model, state, "", alpha=scale)
        return {
            "format": "lora",
            "tensors": len(state),
            "parameters": sum(tensor.numel() for tensor in state.values()),
            "blocks": len(model.blocks),
        }

    expected_state = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if ".frame_wise_attn." in f".{name}."
    }
    missing = sorted(set(expected_state) - set(state))
    unexpected = sorted(set(state) - set(expected_state))
    shape_mismatch = sorted(
        name
        for name in set(expected_state) & set(state)
        if expected_state[name].shape != state[name].shape
    )
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "SwiftCam dense checkpoint mismatch: "
            f"expected={len(expected_state)}, selected={len(state)}, "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatch)}; "
            f"missing_examples={missing[:10]}, "
            f"unexpected_examples={unexpected[:10]}, "
            f"shape_examples={shape_mismatch[:10]}"
        )

    result = model.load_state_dict(state, strict=False)
    adapter_missing = [
        name for name in result.missing_keys if name in expected_state
    ]
    if adapter_missing or result.unexpected_keys:
        raise RuntimeError(
            "SwiftCam dense checkpoint did not load cleanly: "
            f"missing={adapter_missing[:20]}, "
            f"unexpected={result.unexpected_keys[:20]}"
        )
    return {
        "format": "dense",
        "tensors": len(state),
        "parameters": sum(tensor.numel() for tensor in state.values()),
        "blocks": len(model.blocks),
    }


def attach_swiftcam_adapter(
    model,
    checkpoint_path: str,
    swiftcam_repo: str,
    *,
    rope_type: str = "fbank_patch_prope",
    fbank_pairs: int = 16,
    fbank_apply_vo: bool = True,
    scale: float = 1.0,
) -> dict[str, int | str]:
    """Create SwiftCam modules and load a dense or PEFT LoRA checkpoint."""

    initialize_swiftcam_adapter_modules(
        model,
        swiftcam_repo,
        rope_type=rope_type,
        fbank_pairs=fbank_pairs,
        fbank_apply_vo=fbank_apply_vo,
    )
    return _load_swiftcam_state(model, checkpoint_path, scale=scale)


def load_stage1_adapter_checkpoint(
    generator,
    checkpoint_path: str,
) -> dict[str, int | str]:
    """Load a Stage-1/Stage-3 dense adapter into an initialized generator."""

    model = generator.model if hasattr(generator, "model") else generator
    return _load_swiftcam_state(model, checkpoint_path)

def slice_swiftcam_control(control: dict, start: int, length: int) -> dict:
    """Slice full-video camera tensors to the latent frames in one AR chunk."""

    result = {}
    for name, value in control.items():
        if torch.is_tensor(value) and value.ndim >= 3 and value.shape[2] >= start + length:
            result[name] = value[:, :, start : start + length]
        else:
            result[name] = value
    if "token_grid" in result:
        _, height, width = result["token_grid"]
        result["token_grid"] = (length, height, width)
    return result
