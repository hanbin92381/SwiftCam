"""Training entry for SwiftCam."""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Any, Optional

if __package__ in (None, ""):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

import lightning as pl
import torch
from torch.utils.data import ConcatDataset, DataLoader

from diffsynth import ModelManager
from pytorch_lightning.utilities import rank_zero_info

if __package__ in (None, ""):
    from src.camera.control import (
        CameraControlConfig,
        SUPPORTED_ROPE_TYPES,
        camera_control_signature,
        configure_dit,
    )
    from src.data.syncmotion import SyncMotionTensorDataset
    from src.data.multicam import MultiCamTensorDataset
    from src.models.wan_video_swiftcam import WanVideoSwiftCamPipeline
else:
    from .camera.control import (
        CameraControlConfig,
        SUPPORTED_ROPE_TYPES,
        camera_control_signature,
        configure_dit,
    )
    from .data.syncmotion import SyncMotionTensorDataset
    from .data.multicam import MultiCamTensorDataset
    from .models.wan_video_swiftcam import WanVideoSwiftCamPipeline


def parse_module_names(value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated module list while allowing an empty selection."""
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def enable_trainable_patterns(
    model: torch.nn.Module,
    patterns: tuple[str, ...],
) -> dict[str, dict[str, int]]:
    """Enable regular parameters selected by CLI-provided name substrings."""
    stats = {pattern: {"tensors": 0, "params": 0} for pattern in patterns}
    for name, param in model.named_parameters():
        matched = [pattern for pattern in patterns if pattern in name]
        if not matched:
            if ".cam_encoder." in name or name.startswith("control_adapter."):
                raise ValueError(f"Camera encoder parameter {name} must be included in --trainable_module_patterns.")
            continue
        param.requires_grad = True
        for pattern in matched:
            stats[pattern]["tensors"] += 1
            stats[pattern]["params"] += param.numel()
    unmatched = [key for key, counts in stats.items() if not counts["tensors"]]
    if unmatched:
        raise ValueError(f"No parameters matched trainable patterns: {unmatched}")
    return stats


def count_parameters(model: torch.nn.Module) -> tuple[int, int, int]:
    trainable = 0
    frozen = 0
    for param in model.parameters():
        if param.requires_grad:
            trainable += param.numel()
        else:
            frozen += param.numel()
    return trainable, frozen, trainable + frozen


# -----------------------------------------------------------------------------
# Dataset and config helpers
# -----------------------------------------------------------------------------

def resolve_model_path(path: Optional[str]) -> Optional[str | list[str]]:
    """Resolve a model path, glob pattern, or comma-separated path list."""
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


def dataloader_kwargs(*, batch_size: int, num_workers: int, shuffle: bool) -> dict[str, Any]:
    """Build conservative DataLoader kwargs for remote-mounted datasets."""
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = max(1, batch_size // num_workers)
    return kwargs


def build_train_dataset(
    dataset_paths: list[str],
    *,
    metadata_file_name: str,
    num_frames: int,
    height: int,
    width: int,
    translation_scale: float,
    base_model_tag: str,
    dataset_type: str,
) -> ConcatDataset:
    """Load all configured tensor-cache datasets."""
    dataset_class = MultiCamTensorDataset if dataset_type == "multicam" else SyncMotionTensorDataset
    datasets = []
    for path in dataset_paths:
        metadata_path = os.path.join(path, metadata_file_name)
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        datasets.append(
            dataset_class(
                base_path=path,
                metadata_path=metadata_path,
                num_frames=num_frames,
                height=height,
                width=width,
                translation_scale=translation_scale,
                base_model_tag=base_model_tag,
            )
        )
    return ConcatDataset(datasets)


# -----------------------------------------------------------------------------
# Training metrics
# -----------------------------------------------------------------------------

class AverageMeter:
    """Track a running average for scalar training metrics."""
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count


class ScalarEMA:
    """Track an exponential moving average for noisy scalar metrics."""
    def __init__(self, beta: float = 0.98) -> None:
        self.beta = beta
        self.value: Optional[float] = None

    def update(self, val: float) -> float:
        val = float(val)
        if self.value is None:
            self.value = val
        else:
            self.value = self.beta * self.value + (1.0 - self.beta) * val
        return self.value


def compute_grad_norm(parameters) -> Optional[torch.Tensor]:
    """Compute global L2 grad norm over parameters that currently have gradients."""
    total_sq = None
    for param in parameters:
        if param.grad is None:
            continue
        grad = param.grad.detach()
        if grad.is_sparse:
            grad = grad.coalesce().values()
        grad_norm_sq = torch.linalg.vector_norm(grad.float(), ord=2).pow(2)
        total_sq = grad_norm_sq if total_sq is None else total_sq + grad_norm_sq.to(device=total_sq.device)
    return None if total_sq is None else total_sq.sqrt()


def visible_device_count() -> int:
    """Return the visible CUDA device count for effective batch reporting."""
    if torch.cuda.is_available():
        return max(1, torch.cuda.device_count())
    return 1


def format_param_count(num_params: int) -> str:
    """Format parameter counts for startup summaries."""
    return f"{num_params:,} ({num_params / 1_000_000:.2f}M)"


def format_key_value_section(title: str, pairs: list[tuple[str, Any]]) -> list[str]:
    """Format one compact key/value section for terminal summaries."""
    key_width = max(len(key) for key, _ in pairs)
    lines = [f"  [{title}]"]
    for key, value in pairs:
        lines.append(f"    {key:<{key_width}} : {value}")
    return lines


def format_banner(title: str, lines: list[str]) -> str:
    """Wrap startup summary lines in a visible ASCII banner."""
    width = max(96, len(title) + 8, *(len(line) for line in lines))
    border = "=" * width
    return "\n".join(["", border, title.center(width), border, *lines, border])


# -----------------------------------------------------------------------------
# Lightning module
# -----------------------------------------------------------------------------

class TrainModule(pl.LightningModule):
    """Lightning module for SwiftCam camera-control fine-tuning."""

    def __init__(
        self,
        *,
        dit_path: str,
        control_config: CameraControlConfig,
        learning_rate: float = 1e-4,
        height: int = 480,
        width: int = 832,
        use_gradient_checkpointing: bool = True,
        use_gradient_checkpointing_offload: bool = False,
        use_reentrant_checkpointing: bool = False,
        trainable_module_patterns: tuple[str, ...] = (),
        resume_ckpt_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.control_config = control_config
        self.trainable_module_patterns = trainable_module_patterns
        self.learning_rate = learning_rate
        self.height = height
        self.width = width
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.use_reentrant_checkpointing = use_reentrant_checkpointing

        if not self.trainable_module_patterns:
            raise ValueError("Set --trainable_module_patterns to select parameters to train.")

        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        model_manager.load_models([resolve_model_path(dit_path)], state_dict_dtype=torch.bfloat16)
        # patch the loaded Wan backbone with frame-wise target/source attention.
        self.pipe = WanVideoSwiftCamPipeline.from_model_manager(model_manager)
        self.pipe.scheduler.set_timesteps(1000, training=True)

        configure_dit(self.pipe.dit, control_config)
        if resume_ckpt_path is not None:
            self.pipe.load_checkpoint(resume_ckpt_path)
        self.pipe.requires_grad_(False)
        self.pipe.eval()
        self.trainable_module_pattern_stats = enable_trainable_patterns(self.pipe.denoising_model(), self.trainable_module_patterns)

        self.pipe.denoising_model().train()
        self.trainable_parameters_for_logging = [
            param for param in self.pipe.denoising_model().parameters() if param.requires_grad
        ]
        self.trainable_param_count, self.frozen_param_count, self.total_param_count = count_parameters(
            self.pipe.denoising_model()
        )
        if self.trainable_param_count == 0:
            raise ValueError("No trainable parameters were enabled. Check --trainable_module_patterns.")

        self.loss_avg_meter = AverageMeter()
        self.loss_ema_meter = ScalarEMA(beta=0.98)
        self.latest_train_metrics: dict[str, float] = {}

    def current_learning_rate(self) -> float:
        trainer = getattr(self, "trainer", None)
        if trainer is not None and trainer.optimizers:
            return float(trainer.optimizers[0].param_groups[0]["lr"])
        return float(self.learning_rate)

    def log_train_scalar(self, name: str, value, *, prog_bar: bool = False, sync_dist: bool = True) -> None:
        if torch.is_tensor(value):
            value = value.detach().float().mean()
        else:
            value = torch.tensor(float(value), device=self.device, dtype=torch.float32)
        self.log(name, value, prog_bar=prog_bar, logger=True, on_step=True, on_epoch=False, sync_dist=sync_dist)

    def training_step(self, batch: dict[str, Any], batch_idx: int):
        latents = batch["latents"].to(self.device)
        size_batch, size_channel, size_frame2, size_height, size_width = latents.shape
        size_frame = size_frame2 // 2

        context = batch["prompt_emb"]["context"].to(self.device)
        if context.ndim == 4 and context.shape[1] == 1:
            context = context[:, 0]
        prompt_emb = {"context": torch.cat([context, context], dim=0)}

        self.pipe.device = self.device
        camera_kwargs = self.pipe.prepare_camera_control(
            batch["intrinsics"], batch["c2w_frames"],
            height=self.height,
            width=self.width,
            latent_shape=(size_frame, size_height, size_width),
        )

        noise = torch.randn_like(latents)
        timestep_id = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        extra_input = self.pipe.prepare_extra_input(latents)

        origin_latents = latents.clone()
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)
        noisy_latents[:, :, size_frame:, ...] = origin_latents[:, :, size_frame:, ...]
        training_target = self.pipe.scheduler.training_target(latents, noise, timestep)

        noisy_latents = noisy_latents.reshape(size_batch, size_channel, 2, size_frame, size_height, size_width)
        noisy_latents = noisy_latents.permute(2, 0, 1, 3, 4, 5).reshape(2 * size_batch, size_channel, size_frame, size_height, size_width)
        training_target = training_target.reshape(size_batch, size_channel, 2, size_frame, size_height, size_width)
        training_target = training_target.permute(2, 0, 1, 3, 4, 5).reshape(2 * size_batch, size_channel, size_frame, size_height, size_width)

        noise_pred = self.pipe.denoising_model()(
            noisy_latents,
            timestep=timestep,
            **camera_kwargs,
            **prompt_emb,
            **extra_input,
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=self.use_gradient_checkpointing_offload,
            use_reentrant_checkpointing=self.use_reentrant_checkpointing,
        )

        loss = torch.nn.functional.mse_loss(noise_pred[:size_batch].float(), training_target[:size_batch].float())
        loss = (loss * self.pipe.scheduler.training_weight(timestep)).mean()

        loss_value = loss.detach().float().item()
        self.loss_avg_meter.update(loss_value)
        loss_ema = self.loss_ema_meter.update(loss_value)
        lr = self.current_learning_rate()
        self.latest_train_metrics.update({"loss_ema": loss_ema, "loss_avg": self.loss_avg_meter.avg, "lr": lr})
        self.log_train_scalar("loss_ema", loss_ema)
        self.log_train_scalar("loss_avg", self.loss_avg_meter.avg, prog_bar=True)
        self.log_train_scalar("lr", lr, sync_dist=False)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.trainable_parameters_for_logging, lr=self.learning_rate)

    def on_before_optimizer_step(self, optimizer) -> None:
        grad_norm = compute_grad_norm(self.trainable_parameters_for_logging)
        if grad_norm is not None:
            grad_norm_value = grad_norm.detach().float().item()
            self.latest_train_metrics["grad_norm"] = grad_norm_value
            trainer = getattr(self, "trainer", None)
            if trainer is not None and trainer.is_global_zero:
                step = int(trainer.global_step) + 1
                for logger in getattr(trainer, "loggers", []) or []:
                    logger.log_metrics({"grad_norm": grad_norm_value}, step=step)

    def trainable_checkpoint(self, global_rank: int) -> Optional[dict[str, Any]]:
        """Gather and return only trainable parameters, including ZeRO-3 shards."""
        named_parameters = [
            (name, param)
            for name, param in self.pipe.denoising_model().named_parameters()
            if param.requires_grad
        ]
        uses_zero3 = any(hasattr(param, "ds_id") for _, param in named_parameters)
        state_dict: dict[str, torch.Tensor] = {}

        if uses_zero3:
            import deepspeed

            # Every rank must enter each gather context. Gathering one tensor at a
            # time avoids reconstructing the full model on one GPU.
            for name, param in named_parameters:
                if hasattr(param, "ds_id"):
                    with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
                        if global_rank == 0:
                            state_dict[name] = param.detach().cpu().clone()
                elif global_rank == 0:
                    state_dict[name] = param.detach().cpu().clone()
        elif global_rank == 0:
            state_dict = {
                name: param.detach().cpu().clone()
                for name, param in named_parameters
            }

        if global_rank != 0:
            return None
        return {
            "format_version": 1,
            "state_dict": state_dict,
            "training_config": {
                "trainable_module_patterns": list(self.trainable_module_patterns),
                "camera_control_config": camera_control_signature(self.control_config, include_inactive=True),
            },
        }


# -----------------------------------------------------------------------------
# Logging and callbacks
# -----------------------------------------------------------------------------

def print_training_summary(
    args: argparse.Namespace,
    dataset_size: int,
    output_dir: str,
    model: TrainModule,
    logger_name: str,
) -> None:
    """Print the run configuration once before Lightning starts training."""
    num_devices = visible_device_count()
    effective_batch = args.batch_size * args.accumulate_grad_batches * num_devices
    pattern_lines = [
        (pattern, f"{stats['tensors']} tensors, {format_param_count(stats['params'])}")
        for pattern, stats in model.trainable_module_pattern_stats.items()
    ]

    summary: list[str] = []
    summary.extend(
        format_key_value_section(
            "Run",
            [
                ("output_dir", output_dir),
                ("project/run", f"{args.project_name}/{args.run_name or '<none>'}"),
                ("logger", logger_name),
                ("seed", args.seed),
                ("csv_log_dir", os.path.join(output_dir, "csv_logs")),
                ("wandb_mode", os.environ.get("WANDB_MODE", "online") if args.use_wandb else "<disabled>"),
            ],
        )
    )
    summary.extend(
        format_key_value_section(
            "Data",
            [
                ("dataset_path", ", ".join(args.dataset_path)),
                ("dataset_type", args.dataset_type),
                ("metadata_file", args.metadata_file_name),
                ("valid tensor pairs", f"{dataset_size:,}"),
                ("resolution/frames", f"{args.height}x{args.width}x{args.num_frames}"),
                ("translation_scale", args.translation_scale),
            ],
        )
    )
    summary.extend(
        format_key_value_section(
            "Optimization",
            [
                ("batch/accum/devices/effective", f"{args.batch_size}/{args.accumulate_grad_batches}/{num_devices}/{effective_batch}"),
                ("learning_rate", args.learning_rate),
                ("save_every_n_steps", args.save_every_n_steps),
                ("log_every_n_steps", args.log_every_n_steps),
                ("gradient_clip", f"norm <= {args.gradient_clip_val}"),
                ("reentrant_checkpointing", args.use_reentrant_checkpointing),
            ],
        )
    )
    summary.extend(
        format_key_value_section(
            "Camera Control",
            [
                ("camera_injection", model.control_config.camera_injection),
                ("rope_type", model.control_config.rope_type),
                ("camera_reference_mode", model.control_config.camera_reference_mode),
                ("control_adapter_add_tokens", model.control_config.control_adapter_add_tokens),
                ("fbank_pairs", model.control_config.fbank_pairs),
                ("fbank_apply_vo", model.control_config.fbank_apply_vo),
                ("plucker_downscale_factor", model.control_config.plucker_downscale_factor),
                ("control_adapter_init_path", model.control_config.control_adapter_init_path or "<none>"),
            ],
        )
    )
    summary.extend(
        format_key_value_section(
            "Trainable Selection",
            [
                ("regular_patterns", ", ".join(model.trainable_module_patterns) or "<none>"),
            ],
        )
    )
    summary.extend(
        format_key_value_section(
            "Parameters",
            [
                ("trainable", format_param_count(model.trainable_param_count)),
                ("frozen", format_param_count(model.frozen_param_count)),
                ("total", format_param_count(model.total_param_count)),
            ],
        )
    )
    summary.extend(format_key_value_section("Trainable Pattern Matches", pattern_lines))
    rank_zero_info(format_banner("SwiftCam Training Summary", summary))


def build_runtime_config(
    args: argparse.Namespace,
    dataset_size: int,
    output_dir: str,
    model: TrainModule,
) -> dict[str, Any]:
    """Build the experiment config persisted by CSV/WandB/SwanLab loggers."""
    num_devices = visible_device_count()
    config = dict(vars(args))
    config.update(
        {
            "output_dir": output_dir,
            "csv_log_dir": os.path.join(output_dir, "csv_logs"),
            "valid_tensor_pairs": dataset_size,
            "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<all>"),
            "num_visible_devices": num_devices,
            "effective_batch_size": args.batch_size * args.accumulate_grad_batches * num_devices,
            "normalized_camera_injection": model.control_config.camera_injection,
            "normalized_camera_reference_mode": model.control_config.camera_reference_mode,
            "trainable_param_count": model.trainable_param_count,
            "frozen_param_count": model.frozen_param_count,
            "total_param_count": model.total_param_count,
            "trainable_module_patterns": ",".join(model.trainable_module_patterns),
            "trainable_module_pattern_stats": model.trainable_module_pattern_stats,
            "loss_ema_beta": model.loss_ema_meter.beta,
            "gradient_clip_val": args.gradient_clip_val,
            "gradient_clip_algorithm": "norm",
            "wandb_mode": os.environ.get("WANDB_MODE", "online"),
        }
    )
    return config


class CompactTrainLogCallback(pl.Callback):
    """Print a compact scalar line every log interval for terminal logs."""

    def __init__(self, every_n_steps: int) -> None:
        self.every_n_steps = max(1, int(every_n_steps))
        self.last_logged_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if not trainer.is_global_zero:
            return
        step = trainer.global_step
        if step <= 0 or step == self.last_logged_step or step % self.every_n_steps != 0:
            return
        metrics = getattr(pl_module, "latest_train_metrics", {})
        if not metrics:
            return

        def metric_text(name: str, precision: int = 5) -> Optional[str]:
            if name not in metrics:
                return None
            return f"{name}={metrics[name]:.{precision}g}"

        parts = [
            f"step={step}",
            metric_text("loss_ema"),
            metric_text("loss_avg"),
            metric_text("grad_norm"),
            metric_text("lr", precision=4),
        ]
        message = "[train] " + " | ".join(part for part in parts if part is not None)
        progress_bar = getattr(trainer, "progress_bar_callback", None)
        if progress_bar is not None and hasattr(progress_bar, "print"):
            progress_bar.print(message)
        else:
            rank_zero_info(message)
        self.last_logged_step = step


class TrainableParametersCheckpoint(pl.Callback):
    """Save trainable-only SwiftCam deltas periodically and at normal train end."""

    def __init__(self, checkpoint_dir: str, every_n_steps: int) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.every_n_steps = max(1, int(every_n_steps))
        self.last_saved_step = -1

    def _save(self, trainer, pl_module, step: int) -> None:
        # Under ZeRO-3 all ranks participate in gathering trainable shards; only
        # global rank zero receives a payload and performs the atomic write.
        checkpoint = pl_module.trainable_checkpoint(trainer.global_rank)
        if trainer.is_global_zero:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            save_path = os.path.join(self.checkpoint_dir, f"step{step}.ckpt")
            tmp_path = f"{save_path}.tmp.{os.getpid()}"
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, save_path)
            rank_zero_info(f"Saved SwiftCam trainable-parameter checkpoint: {save_path}")
        trainer.strategy.barrier()
        self.last_saved_step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        step = int(trainer.global_step)
        if step <= 0 or step == self.last_saved_step or step % self.every_n_steps != 0:
            return
        self._save(trainer, pl_module, step)

    def on_train_end(self, trainer, pl_module) -> None:
        step = int(trainer.global_step)
        if step > 0 and step != self.last_saved_step:
            self._save(trainer, pl_module, step)


# -----------------------------------------------------------------------------
# Train entry
# -----------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Run training from precomputed tensor caches."""
    pl.seed_everything(args.seed, workers=True)
    rank_zero_info(f"[Info] Loading datasets from: {args.dataset_path}")
    dataset = build_train_dataset(
        args.dataset_path,
        metadata_file_name=args.metadata_file_name,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        translation_scale=args.translation_scale,
        base_model_tag=args.base_model_tag,
        dataset_type=args.dataset_type,
    )
    rank_zero_info(f"[Info] Loaded training dataset with {len(dataset):,} tensor pairs.")
    dataloader = DataLoader(
        dataset,
        **dataloader_kwargs(
            batch_size=args.batch_size,
            num_workers=args.dataloader_num_workers,
            shuffle=True,
        ),
    )
    control_config = CameraControlConfig(
        camera_injection=args.camera_injection,
        rope_type=args.rope_type,
        camera_reference_mode=args.camera_reference_mode,
        plucker_downscale_factor=args.plucker_downscale_factor,
        control_adapter_init_path=args.control_adapter_init_path,
        control_adapter_add_tokens=not args.no_control_adapter_add_tokens,
        fbank_pairs=args.fbank_pairs,
        fbank_apply_vo=args.fbank_apply_vo,
    )
    model = TrainModule(
        dit_path=args.dit_path,
        control_config=control_config,
        learning_rate=args.learning_rate,
        height=args.height,
        width=args.width,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        use_reentrant_checkpointing=args.use_reentrant_checkpointing,
        trainable_module_patterns=parse_module_names(args.trainable_module_patterns),
        resume_ckpt_path=args.resume_ckpt_path,
    )

    if args.run_name:
        output_dir = os.path.join(args.output_path, args.project_name, args.run_name)
    else:
        output_dir = args.output_path
    os.makedirs(output_dir, exist_ok=True)
    runtime_config = build_runtime_config(args, len(dataset), output_dir, model)

    from lightning.pytorch.loggers import CSVLogger

    logger: list[Any] = [
        CSVLogger(
            save_dir=output_dir,
            name="csv_logs",
            version="",
        )
    ]

    if args.use_swanlab:
        from swanlab.integration.pytorch_lightning import SwanLabLogger

        swanlab_config = {"UPPERFRAMEWORK": "DiffSynth-Studio"}
        swanlab_config.update(runtime_config)
        logger.append(
            SwanLabLogger(
                project=args.project_name,
                name=args.run_name or args.project_name,
                config=swanlab_config,
                mode=args.swanlab_mode,
                logdir=os.path.join(output_dir, "swanlog"),
            )
        )
    elif args.use_wandb:
        from lightning.pytorch.loggers import WandbLogger

        logger.append(
            WandbLogger(
                project=args.project_name,
                name=args.run_name,
                config=runtime_config,
                save_dir=output_dir,
                log_model=False,
            )
        )

    # Save only trainable parameters and leave the frozen Wan backbone out.
    checkpoint_callback = TrainableParametersCheckpoint(
        checkpoint_dir=os.path.join(output_dir, "checkpoints"),
        every_n_steps=args.save_every_n_steps,
    )
    callbacks: list[pl.Callback] = [
        checkpoint_callback,
        CompactTrainLogCallback(args.log_every_n_steps),
    ]

    if args.use_swanlab:
        logger_name = "csv+swanlab"
    elif args.use_wandb:
        logger_name = "csv+wandb"
    else:
        logger_name = "csv"
    print_training_summary(args, len(dataset), output_dir, model, logger_name)

    trainer = pl.Trainer(
        max_steps=args.max_steps,
        accelerator="gpu",
        devices=args.devices,
        precision=args.precision,
        strategy=args.training_strategy,
        # SwiftCam owns checkpointing through TrainableParametersCheckpoint;
        # Avoid full Lightning snapshots of the frozen backbone.
        enable_checkpointing=False,
        default_root_dir=output_dir,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=args.log_every_n_steps,
        gradient_clip_val=args.gradient_clip_val,
        gradient_clip_algorithm="norm",
    )
    trainer.fit(model, dataloader)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse SwiftCam training arguments."""
    parser = argparse.ArgumentParser(description="Train SwiftCam")
    parser.add_argument("--dataset_path", nargs="+", type=str, required=True, help="One or more dataset roots.")
    parser.add_argument("--metadata_file_name", type=str, default="metadata.csv")
    parser.add_argument("--dataset_type", choices=["multicam", "syncmotion"], default="multicam")
    parser.add_argument("--output_path", type=str, default="./")
    parser.add_argument("--project_name", type=str, default="SwiftCam")
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--dit_path", type=str, required=True)
    parser.add_argument("--resume_ckpt_path", type=str, default=None)
    parser.add_argument("--base_model_tag", type=str, default="")

    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--training_strategy", type=str, default="deepspeed_stage_1", choices=["auto", "deepspeed_stage_1", "deepspeed_stage_2", "deepspeed_stage_3"])
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--precision", default="bf16-mixed")
    parser.add_argument("--gradient_clip_val", type=float, default=1.0)
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true")
    parser.add_argument("--use_reentrant_checkpointing", default=False, action="store_true")

    parser.add_argument("--log_every_n_steps", type=int, default=50)
    parser.add_argument("--save_every_n_steps", type=int, default=1000)
    parser.add_argument("--use_wandb", default=False, action="store_true")
    parser.add_argument("--use_swanlab", default=False, action="store_true")
    parser.add_argument("--swanlab_mode", default=None)

    parser.add_argument("--translation_scale", type=float, default=100.0, help="Camera translation normalization factor; training and inference must use the same value.")
    parser.add_argument("--camera_injection", type=str, default="none", choices=["none", "pose_mlp", "control_adapter"])
    parser.add_argument("--rope_type", type=str, default="default", choices=SUPPORTED_ROPE_TYPES)
    parser.add_argument("--camera_reference_mode", type=str, default="per_frame", choices=["per_frame", "source_first_frame"], help="P2-RoPE camera reference: synchronized source frame or source video first frame.",
    )
    parser.add_argument("--plucker_downscale_factor", type=int, default=8)
    parser.add_argument("--control_adapter_init_path", type=str, default=None)
    parser.add_argument("--no_control_adapter_add_tokens", default=False, action="store_true")
    parser.add_argument("--fbank_pairs", type=int, default=16)
    parser.add_argument("--fbank_apply_vo", default=False, action="store_true")
    parser.add_argument("--trainable_module_patterns", default="frame_wise_attn.",
                        help="Comma-separated parameter-name substrings to train.")
    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
