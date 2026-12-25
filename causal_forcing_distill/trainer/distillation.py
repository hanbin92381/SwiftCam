import gc
import logging
from utils.dataset import cycle
from utils.dataset import TextDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
from model import DMD
import torch
import wandb
import time
import os
import sys


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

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
        if config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        if getattr(config, "swiftcam_stage3", False):
            self.swiftcam_patch_size = tuple(self.model.generator.model.patch_size)
            if config.swiftcam_repo not in sys.path:
                sys.path.insert(0, config.swiftcam_repo)
            from src.camera.control import CameraControlConfig, prepare_camera_control_inputs

            self.prepare_camera_control_inputs = prepare_camera_control_inputs
            self.swiftcam_control_config = CameraControlConfig(
                camera_injection="none",
                rope_type=config.rope_type,
                camera_reference_mode=config.camera_reference_mode,
                fbank_pairs=config.fbank_pairs,
                fbank_apply_vo=config.fbank_apply_vo,
            )

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "real_score_cpu_offload", False)
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        if getattr(config, "swiftcam_stage3", False):
            from utils.swiftcam_data import build_swiftcam_tensor_dataset

            dataset = build_swiftcam_tensor_dataset(config)
        else:
            dataset = TextDataset(config.data_path)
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
        if getattr(config, "generator_ckpt", False) and not getattr(config, "swiftcam_stage3", False):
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
            self.model.generator.load_state_dict(
                state_dict, strict=True
            )

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        if self.step < config.ema_start_step:
            self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

    def save(self):
        print("Start gathering distributed model states...")
        use_ema = (
            self.generator_ema is not None
            and self.config.ema_start_step < self.step
        )
        if use_ema:
            full_generator_state = self.generator_ema.full_state_dict(
                self.model.generator
            )
        else:
            full_generator_state = fsdp_state_dict(self.model.generator)

        if self.is_main_process:
            checkpoint_dir = os.path.join(
                self.output_path, f"checkpoint_model_{self.step:06d}"
            )
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(
                checkpoint_dir,
                "adapter.pt" if getattr(self.config, "swiftcam_stage3", False) else "model.pt",
            )

            if getattr(self.config, "swiftcam_stage3", False):
                adapter_state = {
                    name: tensor.detach().cpu()
                    for name, tensor in full_generator_state.items()
                    if ".frame_wise_attn." in name
                }
                expected_names = set(self.name_to_trainable_params)
                missing = sorted(expected_names - set(adapter_state))
                unexpected = sorted(set(adapter_state) - expected_names)
                nonfinite = [
                    name for name, tensor in adapter_state.items()
                    if not torch.isfinite(tensor).all()
                ]
                if missing or unexpected or nonfinite:
                    raise RuntimeError(
                        "Refusing to save incomplete SwiftCam Stage3 adapter: "
                        f"missing={missing[:10]}, unexpected={unexpected[:10]}, "
                        f"nonfinite={nonfinite[:10]}"
                    )
                expected_tensors = len(expected_names)
                expected_parameters = sum(
                    adapter_state[name].numel() for name in expected_names
                )
                parameter_count = expected_parameters
                state_dict = {
                    "generator_adapter": adapter_state,
                    "metadata": {
                        "step": self.step,
                        "ema": use_ema,
                        "native_checkpoint": self.config.generator_ckpt,
                        "stage1_adapter_checkpoint": self.config.swiftcam_adapter_checkpoint,
                        "adapter_tensors": expected_tensors,
                        "adapter_parameters": expected_parameters,
                    },
                }
            else:
                state_dict = {
                    "generator_ema" if use_ema else "generator": full_generator_state
                }

            torch.save(state_dict, checkpoint_path)

            # A checkpoint is considered saved only after a clean disk reload
            # verifies all Stage3 adapter keys, shapes and values.
            if getattr(self.config, "swiftcam_stage3", False):
                reloaded = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=False
                )["generator_adapter"]
                if set(reloaded) != set(adapter_state):
                    raise RuntimeError("SwiftCam checkpoint disk reload key mismatch")
                mismatched = [
                    name for name in adapter_state
                    if not torch.equal(reloaded[name], adapter_state[name])
                ]
                if mismatched:
                    raise RuntimeError(
                        f"SwiftCam checkpoint disk reload mismatch: {mismatched[:20]}"
                    )
                print(
                    "[SwiftCam Stage3 checkpoint] "
                    f"step={self.step} ema={use_ema} "
                    f"adapter_tensors={len(adapter_state)}/{expected_tensors} "
                    f"adapter_parameters={parameter_count} verified_on_disk=True",
                    flush=True,
                )
            print("Model saved to", checkpoint_path)

    def save_critic(self):
        print("Start gathering distributed model states...")
        
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        
        state_dict = critic_state_dict

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))
            
    def fwdbwd_one_step(self, batch, train_generator, clean_latent=None):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        if getattr(self.config, "swiftcam_stage3", False):
            return self._fwdbwd_one_step_swiftcam(batch, train_generator)

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        if self.config.i2v:
            # clean_latent = None #original code here
            image_latent = batch["ode_latent"][:, -1][:, 0:1, ].to(
                device=self.device, dtype=self.dtype)
        else:
            # clean_latent = None #original code here
            image_latent = None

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

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator:
            generator_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent,
                initial_latent=image_latent if self.config.i2v else None
            )
           
            generator_loss.backward()
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None
        )

        critic_loss.backward()
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        return critic_log_dict

    def _fwdbwd_one_step_swiftcam(self, batch, train_generator):
        """Run official Stage-3 DMD with a clean SyncMotion source branch."""

        latents = batch["latents"].to(device=self.device, dtype=self.dtype)
        batch_size, channels, paired_frames, latent_height, latent_width = latents.shape
        if paired_frames % 2:
            raise ValueError(f"Expected target/source latent timeline, got {paired_frames}")
        num_frames = paired_frames // 2
        expected_latent_shape = (21, 60, 104)
        if (num_frames, latent_height, latent_width) != expected_latent_shape:
            raise ValueError(
                "SwiftCam Stage3 requires video=81x480x832 / latent=21x60x104, got "
                f"latent={(num_frames, latent_height, latent_width)}"
            )
        if (self.config.num_frames, self.config.height, self.config.width) != (81, 480, 832):
            raise ValueError(
                "SwiftCam Stage3 config resolution must be 81x480x832, got "
                f"{self.config.num_frames}x{self.config.height}x{self.config.width}"
            )

        # Target ground truth is intentionally not used by DMD.  The clean
        # source view supplies the cross-view conditioning for self rollout.
        source_latent = latents[:, :, num_frames:].permute(0, 2, 1, 3, 4).contiguous()
        context = batch["prompt_emb"]["context"].to(device=self.device, dtype=self.dtype)
        if context.ndim == 4 and context.shape[1] == 1:
            context = context[:, 0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"prompt context batch={context.shape[0]} != latent batch={batch_size}"
            )
        conditional_dict = {"prompt_embeds": context}

        with torch.no_grad():
            if not getattr(self, "unconditional_dict", None) \
                    or self.unconditional_dict["prompt_embeds"].shape[0] != batch_size:
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size
                )
                self.unconditional_dict = {
                    key: value.detach() for key, value in unconditional_dict.items()
                }
            unconditional_dict = self.unconditional_dict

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
            if torch.is_tensor(value) else value
            for name, value in prepared["control_camera_dit_input"].items()
        }
        image_or_video_shape = [
            batch_size, num_frames, channels, latent_height, latent_width
        ]

        if train_generator:
            loss, log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=None,
                source_latent=source_latent,
                swiftcam_control=swiftcam_control,
            )
            loss.backward()
            grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator
            )
            log_dict.update({
                "generator_loss": loss,
                "generator_grad_norm": grad_norm,
            })
            return log_dict

        loss, log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=None,
            source_latent=source_latent,
            swiftcam_control=swiftcam_control,
        )
        loss.backward()
        grad_norm = self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic)
        log_dict.update({"critic_loss": loss, "critic_grad_norm": grad_norm})
        return log_dict


    def train(self):
        start_step = self.step
       
        while True:
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0

            # Train the generator
            if TRAIN_GENERATOR:
                self.generator_optimizer.zero_grad(set_to_none=True)
                
                batch = next(self.dataloader)
                generator_log_dict = self.fwdbwd_one_step(batch, True)

                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)
                
                
                

            # Train the critic
            self.critic_optimizer.zero_grad(set_to_none=True)
            batch = next(self.dataloader)
            critic_log_dict = self.fwdbwd_one_step(batch, False)
                
            self.critic_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.config.ema_start_step) and \
                    (self.generator_ema is None) and (self.config.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)

            # Save the model
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # Logging
            if self.is_main_process:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)
                print_interval = getattr(self.config, "print_interval", 10)
                if self.step <= 5 or self.step % print_interval == 0 or TRAIN_GENERATOR:
                    fields = [
                        f"step={self.step}",
                        f"critic_loss={wandb_loss_dict['critic_loss']:.6f}",
                        f"critic_grad_norm={wandb_loss_dict['critic_grad_norm']:.6f}",
                    ]
                    if TRAIN_GENERATOR:
                        fields.extend([
                            f"generator_loss={wandb_loss_dict['generator_loss']:.6f}",
                            f"generator_grad_norm={wandb_loss_dict['generator_grad_norm']:.6f}",
                            f"dmd_grad={wandb_loss_dict['dmdtrain_gradient_norm']:.6f}",
                        ])
                    print("[SwiftCam Stage3] " + " ".join(fields), flush=True)

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time

            max_steps = getattr(self.config, "max_steps", None)
            if max_steps is not None and self.step >= max_steps:
                if not self.config.no_save and self.step % self.config.log_iters != 0:
                    torch.cuda.empty_cache()
                    self.save()
                if self.is_main_process:
                    print(f"Reached max_steps={max_steps}; training complete.", flush=True)
                break
