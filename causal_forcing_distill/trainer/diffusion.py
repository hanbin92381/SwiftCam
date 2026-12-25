from itertools import islice
import gc
import logging

from model import CausalDiffusion
from utils.dataset import cycle, LatentLMDBDataset
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
import torch
import wandb
import time
import os
import math
import sys
from utils.distributed import EMA_FSDP, barrier, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
)

def resume_data_cycle(dataloader, step):
    # Preserve the existing sampler order; skip indices without reading caches.
    offset = step % len(dataloader)
    if offset:
        remaining_batches = list(islice(dataloader.batch_sampler, offset, None))
        remaining_loader = torch.utils.data.DataLoader(
            dataloader.dataset,
            batch_sampler=remaining_batches,
            num_workers=dataloader.num_workers,
            collate_fn=dataloader.collate_fn,
        )
        yield from remaining_loader
    yield from cycle(dataloader)

class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        startup_rank = os.environ.get("RANK", "?")
        print(
            f"[Startup rank={startup_rank}] initializing NCCL process group...",
            flush=True,
        )
        launch_distributed_job()
        global_rank = dist.get_rank()
        print(
            f"[Startup rank={global_rank}] process group ready on "
            f"cuda:{torch.cuda.current_device()}",
            flush=True,
        )

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        print(
            f"[Startup rank={global_rank}] constructing CausalDiffusion and "
            "loading pretrained weights...",
            flush=True,
        )
        self.model = CausalDiffusion(config, device=self.device)
        print(
            f"[Startup rank={global_rank}] CausalDiffusion weights ready; "
            "wrapping generator with FSDP...",
            flush=True,
        )
        if getattr(config, "swiftcam_stage1", False):
            self.swiftcam_patch_size = tuple(self.model.generator.model.patch_size)
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )
        print(
            f"[Startup rank={global_rank}] generator FSDP ready",
            flush=True,
        )

        if self.model.text_encoder is not None:
            self.model.text_encoder = fsdp_wrap(
                self.model.text_encoder,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=config.text_encoder_fsdp_wrap_strategy
            )

        if self.model.vae is not None and (not config.no_visualize or config.load_raw_video):
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if getattr(config, "swiftcam_stage1", False):
            if config.swiftcam_repo not in sys.path:
                sys.path.insert(0, config.swiftcam_repo)
            from src.camera.control import CameraControlConfig, prepare_camera_control_inputs
            from utils.swiftcam_data import build_swiftcam_tensor_dataset

            dataset = build_swiftcam_tensor_dataset(config)
            self.prepare_camera_control_inputs = prepare_camera_control_inputs
            self.swiftcam_control_config = CameraControlConfig(
                camera_injection="none",
                rope_type=config.rope_type,
                camera_reference_mode=config.camera_reference_mode,
                fbank_pairs=config.fbank_pairs,
                fbank_apply_vo=config.fbank_apply_vo,
            )
        else:
            dataset = LatentLMDBDataset(config.data_path, max_pair=int(1e8))
       
        self.dataset = dataset
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True, seed=getattr(config, "sampler_seed", 0))
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)

        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if (ema_weight is not None) and (ema_weight > 0.0):
            print(f"Setting up EMA with weight {ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "generator_ckpt", False) and not getattr(
            config, "swiftcam_stage1", False
        ):
            print(f"Loading pretrained generator from {config.generator_ckpt}")
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict:
                state_dict = state_dict["generator"]
                fixed = {}
                for k, v in state_dict.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            elif "model" in state_dict:
                state_dict = state_dict["model"]
            elif "generator_ema" in state_dict:
                gen_sd = state_dict["generator_ema"]
                fixed = {}
                for k, v in gen_sd.items():
                    if k.startswith("model._fsdp_wrapped_module."):
                        k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                    fixed[k] = v
                state_dict = fixed
            incompatible = self.model.generator.load_state_dict(
                state_dict,
                strict=not getattr(config, "swiftcam_stage1", False),
            )
        if getattr(config, "swiftcam_stage1", False):
            resume_path = getattr(config, "swiftcam_resume_ckpt", "")
            if resume_path:
                resume_state = torch.load(
                    resume_path,
                    map_location="cpu",
                    weights_only=False,
                )
                adapter_state = resume_state["generator_adapter"]
                resumed = self.model.generator.load_state_dict(
                    adapter_state,
                    strict=False,
                )
                if resumed.unexpected_keys:
                    raise RuntimeError(
                        f"Unexpected resume adapter keys: {resumed.unexpected_keys[:20]}"
                    )
                self.step = int(resume_state.get("step", 0))
                self.dataloader = resume_data_cycle(dataloader, self.step)
                print(
                    f"[SwiftCam Stage1] resumed adapter at step={self.step} "
                    f"from {resume_path}",
                    flush=True,
                )

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm = 10.0
        self.previous_time = None
        self.delta_mean = None
        self.rtf_ema_ratio = getattr(self.config, "rtf_ema_ratio", 0.9) 
        self.eval_interval = getattr(self.config, "eval_interval", 0)      # 0 => disable
        self.eval_frames = getattr(self.config, "eval_num_output_frames", 21)
        self.eval_init = getattr(self.config, "eval_num_init_frames", 3)
        self.rtf_single_gpu_batch = getattr(self.config, "rtf_single_gpu_batch", 1)
        self.given_first_chunk = getattr(self.config, "given_first_chunk", True)
        if self.eval_interval:
            self.pipeline = CausalDiffusionInferencePipeline(config, device=self.device)
            self.pipeline.generator = self.model.generator
            self.pipeline.text_encoder = self.model.text_encoder
            
    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)

        if getattr(self.config, "swiftcam_stage1", False):
            adapter_state = {
                name: tensor
                for name, tensor in generator_state_dict.items()
                if ".frame_wise_attn." in f".{name}."
            }
            if self.is_main_process:
                checkpoint_dir = os.path.join(
                    self.output_path,
                    f"checkpoint_model_{self.step:06d}",
                )
                os.makedirs(checkpoint_dir, exist_ok=True)
                save_path = os.path.join(checkpoint_dir, "adapter.pt")
                torch.save(
                    {
                        "step": self.step,
                        "generator_adapter": adapter_state,
                        "base_checkpoint": self.config.generator_ckpt,
                        "swiftcam_init_checkpoint": self.config.swiftcam_checkpoint,
                    },
                    save_path,
                )
                print(
                    f"SwiftCam adapter saved to {save_path} "
                    f"({len(adapter_state)} tensors)",
                    flush=True,
                )
            return

        if self.config.ema_start_step < self.step:
            state_dict = {
                "generator": generator_state_dict,
                "generator_ema": self.generator_ema.full_state_dict(self.model.generator),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))

    def train_one_step(self, batch):
        self.log_iters = 1

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        if getattr(self.config, "swiftcam_stage1", False):
            self._train_one_step_swiftcam(batch)
            return

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if not self.config.load_raw_video:  # precomputed latent
            clean_latent = batch["clean_latent"].to(
                device=self.device, dtype=self.dtype)
        else:  # encode raw video to latent
            frames = batch["frames"].to(
                device=self.device, dtype=self.dtype)
           
            with torch.no_grad():
                clean_latent = self.model.vae.encode_to_latent(
                    frames).to(device=self.device, dtype=self.dtype)
        image_latent = clean_latent[:, 0:1, ]

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts) 
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

        # Step 3: Train the generator
        generator_loss, log_dict = self.model.generator_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent
        )
        self.generator_optimizer.zero_grad()
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(
            self.max_grad_norm)
        self.generator_optimizer.step()

        # Increment the step since we finished gradient update
        self.step += 1

        wandb_loss_dict = {
            "generator_loss": generator_loss.item(),
            "generator_grad_norm": generator_grad_norm.item(),
        }

        # Step 4: Logging
        if self.is_main_process:
            if not self.disable_wandb:
                wandb.log(wandb_loss_dict, step=self.step)

        if self.step % self.config.gc_interval == 0:
            if dist.get_rank() == 0:
                logging.info("DistGarbageCollector: Running GC.")
            gc.collect()

    def _train_one_step_swiftcam(self, batch):
        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        latents = batch["latents"].to(device=self.device, dtype=self.dtype)
        batch_size, channels, paired_frames, latent_height, latent_width = latents.shape
        if paired_frames % 2:
            raise ValueError(f"Expected target/source latent timeline, got {paired_frames}")
        num_frames = paired_frames // 2
        expected_video_shape = (81, 480, 832)
        expected_latent_shape = (21, 60, 104)
        actual_video_shape = (
            (num_frames - 1) * 4 + 1,
            latent_height * 8,
            latent_width * 8,
        )
        if (num_frames, latent_height, latent_width) != expected_latent_shape:
            raise ValueError(
                "SyncMotion sample resolution mismatch: expected each branch to be "
                f"video={expected_video_shape} / latent={expected_latent_shape}, got "
                f"video={actual_video_shape} / latent="
                f"{(num_frames, latent_height, latent_width)}"
            )
        if (self.config.height, self.config.width) != expected_video_shape[1:]:
            raise ValueError(
                "SwiftCam Stage1 config must use height=480 and width=832, got "
                f"height={self.config.height}, width={self.config.width}"
            )
        target_latent = latents[:, :, :num_frames].permute(0, 2, 1, 3, 4).contiguous()
        source_latent = latents[:, :, num_frames:].permute(0, 2, 1, 3, 4).contiguous()

        context = batch["prompt_emb"]["context"].to(
            device=self.device,
            dtype=self.dtype,
        )
        if context.ndim == 4 and context.shape[1] == 1:
            context = context[:, 0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"prompt context batch={context.shape[0]} != latent batch={batch_size}"
            )
        conditional_dict = {
            "prompt_embeds": torch.cat([context, context], dim=0)
        }

        prepared = self.prepare_camera_control_inputs(
            batch["intrinsics"],
            batch["c2w_frames"],
            self.swiftcam_control_config,
            image_height=self.config.height,
            image_width=self.config.width,
            latent_shape=(num_frames, latent_height, latent_width),
            patch_size=self.swiftcam_patch_size,
            device=self.device,
            dtype=self.dtype,
        )
        swiftcam_control = {
            name: value.to(device=self.device, dtype=self.dtype)
            if torch.is_tensor(value)
            else value
            for name, value in prepared["control_camera_dit_input"].items()
        }

        generator_loss, log_dict = self.model.generator_loss_swiftcam(
            target_latent=target_latent,
            source_latent=source_latent,
            conditional_dict=conditional_dict,
            swiftcam_control=swiftcam_control,
        )
        self.generator_optimizer.zero_grad(set_to_none=True)
        generator_loss.backward()
        generator_grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm)
        self.generator_optimizer.step()
        self.step += 1

        if self.is_main_process and (self.step <= 5 or self.step % self.config.print_interval == 0):
            print(
                f"[SwiftCam Stage1] step={self.step} "
                f"loss={generator_loss.item():.6f} "
                f"grad_norm={generator_grad_norm.item():.6f} "
                f"timestep_mean={log_dict['timestep_mean'].item():.2f}",
                flush=True,
            )
        if self.is_main_process and not self.disable_wandb:
            wandb.log(
                {
                    "generator_loss": generator_loss.item(),
                    "generator_grad_norm": generator_grad_norm.item(),
                    "timestep_mean": log_dict["timestep_mean"].item(),
                },
                step=self.step,
            )
        if self.step % self.config.gc_interval == 0:
            gc.collect()


    def train(self):

        while True:
            batch = next(self.dataloader)
            self.train_one_step(batch)
                
            if (not self.config.no_save) and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            barrier()
            max_steps = getattr(self.config, "max_steps", 0)
            if max_steps and self.step >= max_steps:
                if (not self.config.no_save) and self.step % self.config.log_iters != 0:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                barrier()
                if self.is_main_process:
                    print(f"[SwiftCam Stage1] reached max_steps={max_steps}", flush=True)
                break
            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time
