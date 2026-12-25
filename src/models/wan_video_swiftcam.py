import torch, os
from einops import rearrange
import numpy as np
from PIL import Image
from tqdm import tqdm

from diffsynth.models import ModelManager
from diffsynth.models.wan_video_text_encoder import WanTextEncoder
from diffsynth.models.wan_video_vae import WanVideoVAE
from diffsynth.models.wan_video_image_encoder import WanImageEncoder
from diffsynth.schedulers.flow_match import FlowMatchScheduler
from diffsynth.pipelines.base import BasePipeline
from diffsynth.prompters import WanPrompter

from diffsynth.vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear
from diffsynth.models.wan_video_text_encoder import T5RelativeEmbedding, T5LayerNorm
from diffsynth.models.wan_video_vae import RMS_norm, CausalConv3d, Upsample

from . import wan_video_dit as local_wan_dit
from ..camera.control import prepare_camera_control_inputs
from .wan_video_dit import RMSNorm, WanModel



class WanVideoSwiftCamPipeline(BasePipeline):
    """Wan video pipeline extended with SwiftCam frame-wise camera control."""

    def __init__(self, device="cuda", torch_dtype=torch.float16, tokenizer_path=None):
        super().__init__(device=device, torch_dtype=torch_dtype)
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter(tokenizer_path=tokenizer_path)
        self.text_encoder: WanTextEncoder = None
        self.image_encoder: WanImageEncoder = None
        self.dit: WanModel = None
        self.vae: WanVideoVAE = None
        self.model_names = ['text_encoder', 'dit', 'vae']
        self.height_division_factor = 16
        self.width_division_factor = 16


    def enable_vram_management(self, num_persistent_param_in_dit=None):
        dtype = next(iter(self.text_encoder.parameters())).dtype
        enable_vram_management(
            self.text_encoder,
            module_map = {
                torch.nn.Linear: AutoWrappedLinear,
                torch.nn.Embedding: AutoWrappedModule,
                T5RelativeEmbedding: AutoWrappedModule,
                T5LayerNorm: AutoWrappedModule,
            },
            module_config = dict(
                offload_dtype=dtype,
                offload_device="cpu",
                onload_dtype=dtype,
                onload_device="cpu",
                computation_dtype=self.torch_dtype,
                computation_device=self.device,
            ),
        )
        dtype = next(iter(self.dit.parameters())).dtype
        enable_vram_management(
            self.dit,
            module_map = {
                torch.nn.Linear: AutoWrappedLinear,
                torch.nn.Conv3d: AutoWrappedModule,
                torch.nn.LayerNorm: AutoWrappedModule,
                RMSNorm: AutoWrappedModule,
            },
            module_config = dict(
                offload_dtype=dtype,
                offload_device="cpu",
                onload_dtype=dtype,
                onload_device=self.device,
                computation_dtype=self.torch_dtype,
                computation_device=self.device,
            ),
            max_num_param=num_persistent_param_in_dit,
            overflow_module_config = dict(
                offload_dtype=dtype,
                offload_device="cpu",
                onload_dtype=dtype,
                onload_device="cpu",
                computation_dtype=self.torch_dtype,
                computation_device=self.device,
            ),
        )
        dtype = next(iter(self.vae.parameters())).dtype
        enable_vram_management(
            self.vae,
            module_map = {
                torch.nn.Linear: AutoWrappedLinear,
                torch.nn.Conv2d: AutoWrappedModule,
                RMS_norm: AutoWrappedModule,
                CausalConv3d: AutoWrappedModule,
                Upsample: AutoWrappedModule,
                torch.nn.SiLU: AutoWrappedModule,
                torch.nn.Dropout: AutoWrappedModule,
            },
            module_config = dict(
                offload_dtype=dtype,
                offload_device="cpu",
                onload_dtype=dtype,
                onload_device=self.device,
                computation_dtype=self.torch_dtype,
                computation_device=self.device,
            ),
        )
        if self.image_encoder is not None:
            dtype = next(iter(self.image_encoder.parameters())).dtype
            enable_vram_management(
                self.image_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        self.enable_cpu_offload()


    def fetch_models(self, model_manager: ModelManager):
        text_encoder_model_and_path = model_manager.fetch_model("wan_video_text_encoder", require_model_path=True)
        if text_encoder_model_and_path is not None:
            self.text_encoder, tokenizer_path = text_encoder_model_and_path
            self.prompter.fetch_models(self.text_encoder)
            self.prompter.fetch_tokenizer(os.path.join(os.path.dirname(tokenizer_path), "google/umt5-xxl"))
        self.dit = model_manager.fetch_model("wan_video_dit")
        if self.dit is not None and not isinstance(self.dit, WanModel):
            # ModelManager is still the shared DiffSynth loader, so it builds
            # diffsynth.models.wan_video_dit modules. The copied src classes
            # keep the same module layout; rebinding class objects lets src
            # train/infer use src.models.wan_video_dit methods without duplicating
            # the Wan2.1 1.3B DiT weights.
            local_classes = {
                name: getattr(local_wan_dit, name)
                for name in (
                    "WanModel",
                    "DiTBlock",
                    "SelfAttention",
                    "CrossAttention",
                    "MLP",
                    "Head",
                    "RMSNorm",
                    "AttentionModule",
                )
                if hasattr(local_wan_dit, name)
            }
            for module in self.dit.modules():
                local_class = local_classes.get(module.__class__.__name__)
                if local_class is not None and module.__class__ is not local_class:
                    module.__class__ = local_class
        self.vae = model_manager.fetch_model("wan_video_vae")
        self.image_encoder = model_manager.fetch_model("wan_video_image_encoder")
        # SwiftCam supports Wan2.1 only: VAE 8x downsampling plus DiT patch 2 gives 16.
        if self.vae is not None and self.dit is not None:
            factor = self.vae.upsampling_factor * self.dit.patch_size[1]
            self.height_division_factor = factor
            self.width_division_factor = factor


    @staticmethod
    def from_model_manager(model_manager: ModelManager, torch_dtype=None, device=None):
        if device is None: device = model_manager.device
        if torch_dtype is None: torch_dtype = model_manager.torch_dtype
        pipe = WanVideoSwiftCamPipeline(device=device, torch_dtype=torch_dtype)
        pipe.fetch_models(model_manager)
        return pipe


    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        # SwiftCam adapters omit the frozen Wan parameters.
        state_dict = checkpoint.get("state_dict", checkpoint)
        if not any(name in state_dict for name, _ in self.dit.named_parameters()):
            raise ValueError(f"No matching SwiftCam parameters found in {checkpoint_path}")
        self.dit.load_state_dict(state_dict, strict=False)
        return checkpoint

    def denoising_model(self):
        return self.dit


    def encode_prompt(self, prompt, positive=True):
        prompt_emb = self.prompter.encode_prompt(prompt, positive=positive, device=self.device)
        return {"context": prompt_emb}


    def encode_image(self, image, num_frames, height, width):
        image = self.preprocess_image(image.resize((width, height))).to(self.device)
        clip_context = self.image_encoder.encode_image([image])
        msk = torch.ones(1, num_frames, height//8, width//8, device=self.device)
        msk[:, 1:] = 0
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]

        vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)
        y = self.vae.encode([vae_input.to(dtype=self.torch_dtype, device=self.device)], device=self.device)[0]
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        clip_context = clip_context.to(dtype=self.torch_dtype, device=self.device)
        y = y.to(dtype=self.torch_dtype, device=self.device)
        return {"clip_feature": clip_context, "y": y}


    def tensor2video(self, frames):
        frames = rearrange(frames, "C T H W -> T H W C")
        frames = ((frames.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
        frames = [Image.fromarray(frame) for frame in frames]
        return frames


    def prepare_extra_input(self, latents=None):
        return {}


    def encode_video(self, input_video, tiled=True, tile_size=(34, 34), tile_stride=(18, 16)):
        latents = self.vae.encode(input_video, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        return latents


    def decode_video(self, latents, tiled=True, tile_size=(34, 34), tile_stride=(18, 16)):
        frames = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        return frames


    def prepare_camera_control(
        self,
        intrinsics,
        c2w_frames,
        *,
        height: int,
        width: int,
        latent_shape,
        patch_size=None,
    ):
        if self.dit is None:
            raise ValueError("Cannot prepare camera control before pipe.dit is loaded.")
        config = getattr(self.dit, "camera_control_config", None)
        if config is None:
            raise ValueError("pipe.dit.camera_control_config is missing; call configure_dit() before training or inference.")
        if intrinsics is None or c2w_frames is None:
            raise ValueError("Camera control requires raw intrinsics and full-frame c2w_frames.")
        if patch_size is None:
            patch_size = tuple(self.dit.patch_size)
        return prepare_camera_control_inputs(
            intrinsics, c2w_frames, config,
            image_height=height,
            image_width=width,
            device=self.device,
            dtype=self.torch_dtype,
            latent_shape=tuple(latent_shape),
            patch_size=tuple(patch_size),
        )


    @torch.no_grad()
    def __call__(
        self,
        prompt,
        negative_prompt="",
        source_video=None,
        intrinsics=None,
        c2w_frames=None,
        input_image=None,
        input_video=None,
        denoising_strength=1.0,
        seed=None,
        rand_device="cpu",
        height=480,
        width=832,
        num_frames=81,
        cfg_scale=5.0,
        num_inference_steps=20,
        sigma_shift=5.0,
        tiled=True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
        progress_bar_cmd=tqdm,
    ):
        # Parameter check
        height, width = self.check_resize_height_width(height, width)
        if num_frames < 1 or num_frames % 4 != 1:
            raise ValueError("Wan requires 4n + 1 frames for both source video and camera poses.")

        # Tiler parameters
        tiler_kwargs = {"tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride}

        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)

        # Initialize noise
        z_dim = self.vae.z_dim
        ds = self.vae.upsampling_factor
        noise = self.generate_noise((1, z_dim, (num_frames - 1) // 4 + 1, height//ds, width//ds), seed=seed, device=rand_device, dtype=torch.float32)
        noise = noise.to(dtype=self.torch_dtype, device=self.device)
        if input_video is not None:
            self.load_models_to_device(['vae'])
            input_video = self.preprocess_images(input_video)
            input_video = torch.stack(input_video, dim=2).to(dtype=self.torch_dtype, device=self.device)
            latents = self.encode_video(input_video, **tiler_kwargs).to(dtype=self.torch_dtype, device=self.device)
            latents = self.scheduler.add_noise(latents, noise, timestep=self.scheduler.timesteps[0])
        else:
            latents = noise

        # Encode source video
        self.load_models_to_device(['vae'])
        source_video = source_video.to(dtype=self.torch_dtype, device=self.device)
        source_latents = self.encode_video(source_video, **tiler_kwargs).to(dtype=self.torch_dtype, device=self.device)

        # Prepare camera info
        camera_kwargs = self.prepare_camera_control(
            intrinsics, c2w_frames,
            height=height,
            width=width,
            latent_shape=tuple(latents.shape[2:]),
        )
        control_camera_dit_input = camera_kwargs["control_camera_dit_input"]
        control_camera_latents_input = camera_kwargs["control_camera_latents_input"]
        if control_camera_latents_input is not None:
            control_camera_latents_input = control_camera_latents_input.to(dtype=self.torch_dtype, device=self.device)
        if control_camera_dit_input is not None:
            control_camera_dit_input = {
                key: value.to(dtype=self.torch_dtype, device=self.device) if torch.is_tensor(value) else value
                for key, value in control_camera_dit_input.items()
            }

        # Encode prompts
        self.load_models_to_device(["text_encoder"])
        prompt_emb_posi = self.encode_prompt(prompt, positive=True)
        prompt_emb_posi["context"] = torch.cat([prompt_emb_posi["context"], prompt_emb_posi["context"]], dim=0)
        if cfg_scale != 1.0:
            prompt_emb_nega = self.encode_prompt(negative_prompt, positive=False)
            prompt_emb_nega["context"] = torch.cat([prompt_emb_nega["context"], prompt_emb_nega["context"]], dim=0)

        # Encode image
        if input_image is not None and self.image_encoder is not None:
            self.load_models_to_device(["image_encoder", "vae"])
            image_emb = self.encode_image(input_image, num_frames, height, width)
        else:
            image_emb = {}

        # Extra input
        extra_input = self.prepare_extra_input(latents)

        # Denoise
        self.load_models_to_device(["dit"])
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            latents_input = torch.cat([latents, source_latents], dim=0)

            # Use the same DiT forward and target/source ordering as training.
            kwargs = dict(
                timestep=timestep,
                control_camera_dit_input=control_camera_dit_input,
                control_camera_latents_input=control_camera_latents_input,
                **image_emb,
                **extra_input,
            )
            noise_pred = self.dit(latents_input, **prompt_emb_posi, **kwargs)
            if cfg_scale != 1.0:
                negative = self.dit(latents_input, **prompt_emb_nega, **kwargs)
                noise_pred = negative + cfg_scale * (noise_pred - negative)

            # Only the target is denoised. Source latents stay fixed.
            latents = self.scheduler.step(
                noise_pred[:latents.shape[0]], self.scheduler.timesteps[progress_id], latents,
            )

        # Decode
        self.load_models_to_device(['vae'])
        frames = self.decode_video(latents, **tiler_kwargs)
        self.load_models_to_device([])
        frames = self.tensor2video(frames[0])

        return frames
