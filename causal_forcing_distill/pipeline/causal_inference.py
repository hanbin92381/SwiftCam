from typing import List, Optional
import time
import torch

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, move_model_to_device_with_memory_preservation
import tqdm

from swiftcam_adapter import slice_swiftcam_control

class CausalInferencePipeline(torch.nn.Module):
    def __init__(
            self,
            args,
            device,
            generator=None,
            text_encoder=None,
            vae=None
    ):
        super().__init__()
        # Step 1: Initialize all models
        self.generator = WanDiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=True) if generator is None else generator
        self.text_encoder = WanTextEncoder() if text_encoder is None else text_encoder
        self.vae = WanVAEWrapper() if vae is None else vae

        # Step 2: Initialize all causal hyperparmeters
        self.scheduler = self.generator.get_scheduler()
        self.denoising_step_list = torch.tensor(
            args.denoising_step_list, dtype=torch.long)
        if args.warp_denoising_step:
            timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
            self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # Optional: separate denoising schedule for the first chunk (block 0).
        # If the config does not provide `denoising_step_list_first_chunk`, the
        # first chunk uses the same schedule as the rest (backwards compatible).
        if hasattr(args, "denoising_step_list_first_chunk") and args.denoising_step_list_first_chunk is not None:
            self.denoising_step_list_first_chunk = torch.tensor(
                args.denoising_step_list_first_chunk, dtype=torch.long)
            if args.warp_denoising_step:
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32)))
                self.denoising_step_list_first_chunk = timesteps[1000 - self.denoising_step_list_first_chunk]
        else:
            self.denoising_step_list_first_chunk = None

        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560

        self.kv_cache1 = None
        self.args = args
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = args.independent_first_frame
        self.local_attn_size = self.generator.model.local_attn_size

        # Timing state; populated only when `report_timing=True` is passed to
        # `inference()`. Kept as attributes so callers can read them afterward.
        self.last_generation_time = None
        self.first_chunk_time = None

        print(f"KV inference with {self.num_frame_per_block} frames per block")

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

    def inference(
        self,
        noise: torch.Tensor,
        text_prompts: List[str],
        initial_latent: Optional[torch.Tensor] = None,
        return_latents: bool = False,
        profile: bool = False,
        low_memory: bool = False,
        rectified_tf = False,
        report_timing: bool = False,
        source_latent: Optional[torch.Tensor] = None,
        swiftcam_control: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Perform inference on the given noise and text prompts.
        Inputs:
            noise (torch.Tensor): The input noise tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
            text_prompts (List[str]): The list of text prompts.
            initial_latent (torch.Tensor): The initial latent tensor of shape
                (batch_size, num_input_frames, num_channels, height, width).
                If num_input_frames is 1, perform image to video.
                If num_input_frames is greater than 1, perform video extension.
            return_latents (bool): Whether to return the latents.
        Outputs:
            video (torch.Tensor): The generated video tensor of shape
                (batch_size, num_output_frames, num_channels, height, width).
                It is normalized to be in the range [0, 1].
        """
        batch_size, num_frames, num_channels, height, width = noise.shape
        paired_swiftcam = source_latent is not None
        if paired_swiftcam:
            if initial_latent is not None:
                raise ValueError("SwiftCam paired inference does not support initial_latent")
            if swiftcam_control is None:
                raise ValueError("source_latent requires swiftcam_control")
            if tuple(source_latent.shape) != tuple(noise.shape):
                raise ValueError(
                    f"source_latent must match noise shape {tuple(noise.shape)}, "
                    f"got {tuple(source_latent.shape)}"
                )
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            # default here
            # self.independent_first_frame: False
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames

        # Optional: start generation timer (excludes VAE decode). Only runs
        # when the caller explicitly opts in.
        if report_timing:
            torch.cuda.synchronize()
            self._gen_start_time = time.time()

        conditional_dict = self.text_encoder(
            text_prompts=text_prompts
        )
        if paired_swiftcam:
            # Branch order is [all targets, all sources], matching the reshape in
            # CausalWanAttentionBlock's SwiftCam pre-attention path.
            conditional_dict = dict(conditional_dict)
            conditional_dict["prompt_embeds"] = torch.cat(
                [conditional_dict["prompt_embeds"], conditional_dict["prompt_embeds"]],
                dim=0,
            )

        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Set up profiling if requested
        if profile:
            init_start = torch.cuda.Event(enable_timing=True)
            init_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            vae_start = torch.cuda.Event(enable_timing=True)
            vae_end = torch.cuda.Event(enable_timing=True)
            block_times = []
            block_start = torch.cuda.Event(enable_timing=True)
            block_end = torch.cuda.Event(enable_timing=True)
            init_start.record()

        cache_batch_size = batch_size * (2 if paired_swiftcam else 1)
        if self.kv_cache1 is not None:
            first_cache = self.kv_cache1[0]
            has_paired_cache = "target" in first_cache and "source" in first_cache
            if paired_swiftcam:
                if not has_paired_cache \
                    or first_cache["target"]["k"].shape[0] != batch_size \
                    or first_cache["source"]["k"].shape[0] != batch_size:
                    self.kv_cache1 = None
            elif has_paired_cache or first_cache["k"].shape[0] != cache_batch_size:
                self.kv_cache1 = None

        # Step 1: Initialize KV cache to all zeros
        if self.kv_cache1 is None:
            if paired_swiftcam:
                self._initialize_paired_kv_cache(
                    batch_size=batch_size,
                    dtype=noise.dtype,
                    device=noise.device,
                )
            else:
                self._initialize_kv_cache(
                    batch_size=cache_batch_size,
                    dtype=noise.dtype,
                    device=noise.device,
                )
            self._initialize_crossattn_cache(
                batch_size=cache_batch_size,
                dtype=noise.dtype,
                device=noise.device
            )
        else:
            # reset cross attn cache
            for block_index in range(self.num_transformer_blocks):
                self.crossattn_cache[block_index]["is_init"] = False
            # reset kv cache
            for block_cache in self.kv_cache1:
                branch_caches = (
                    (block_cache["target"], block_cache["source"])
                    if paired_swiftcam
                    else (block_cache,)
                )
                for branch_cache in branch_caches:
                    branch_cache["global_end_index"].zero_()
                    branch_cache["local_end_index"].zero_()

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None:
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            if self.independent_first_frame:
                # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
                assert (num_input_frames - 1) % self.num_frame_per_block == 0
                num_input_blocks = (num_input_frames - 1) // self.num_frame_per_block
                output[:, :1] = initial_latent[:, :1]
                self.generator(
                    noisy_image_or_video=initial_latent[:, :1],
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                current_start_frame += 1
            else:
                # Assume num_input_frames is self.num_frame_per_block * num_input_blocks
                assert num_input_frames % self.num_frame_per_block == 0
                num_input_blocks = num_input_frames // self.num_frame_per_block

            for _ in range(num_input_blocks):
                current_ref_latents = \
                    initial_latent[:, current_start_frame:current_start_frame + self.num_frame_per_block]
                output[:, current_start_frame:current_start_frame + self.num_frame_per_block] = current_ref_latents
                self.generator(
                    noisy_image_or_video=current_ref_latents,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length,
                )
                current_start_frame += self.num_frame_per_block

        if profile:
            init_end.record()
            torch.cuda.synchronize()
            diffusion_start.record()

        def run_generator(target_input, timestep, start_frame, frame_count):
            if not paired_swiftcam:
                return self.generator(
                    noisy_image_or_video=target_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=start_frame * self.frame_seq_length,
                )

            source_chunk = source_latent[:, start_frame : start_frame + frame_count]
            paired_input = torch.cat([target_input, source_chunk], dim=0)
            paired_timestep = torch.cat([timestep, timestep], dim=0)
            if not torch.equal(
                paired_timestep[:batch_size],
                paired_timestep[batch_size:],
            ):
                raise RuntimeError("SwiftCam target/source timesteps must be identical")
            chunk_control = slice_swiftcam_control(swiftcam_control, start_frame, frame_count)
            flow_pred, denoised_pred = self.generator(
                noisy_image_or_video=paired_input,
                conditional_dict=conditional_dict,
                timestep=paired_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=start_frame * self.frame_seq_length,
                swiftcam_control=chunk_control,
            )
            return flow_pred[:batch_size], denoised_pred[:batch_size]

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        for block_index, current_num_frames in enumerate(tqdm.tqdm(all_num_frames)):
            # Optional: time the first block (TTFC). Excludes the KV-cache
            # refresh pass that follows the main denoising.
            if report_timing and block_index == 0:
                torch.cuda.synchronize()
                _first_block_start = time.time()

            if profile:
                block_start.record()

            noisy_input = noise[
                :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

            # Select denoising schedule: block 0 may use a dedicated schedule
            # when provided by the config; otherwise all blocks share the same list.
            current_denoising_list = (
                self.denoising_step_list_first_chunk
                if block_index == 0 and self.denoising_step_list_first_chunk is not None
                else self.denoising_step_list
            )

            # Step 3.1: Spatial denoising loop
            for index, current_timestep in enumerate(current_denoising_list):
                # set current timestep
                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64) * current_timestep

                if index < len(current_denoising_list) - 1:
                    _, denoised_pred = run_generator(
                        noisy_input,
                        timestep,
                        current_start_frame,
                        current_num_frames,
                    )
                    next_timestep = current_denoising_list[index + 1]
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1),
                        torch.randn_like(denoised_pred.flatten(0, 1)),
                        next_timestep * torch.ones(
                            [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                    ).unflatten(0, denoised_pred.shape[:2])
                else:
                    # for getting real output
                    _, denoised_pred = run_generator(
                        noisy_input,
                        timestep,
                        current_start_frame,
                        current_num_frames,
                    )

            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Record first-chunk latency (denoising only, before KV cache refresh).
            if report_timing and block_index == 0:
                torch.cuda.synchronize()
                self.first_chunk_time = time.time() - _first_block_start
                print(f"First chunk time: {self.first_chunk_time:.2f}s")

            # Step 3.3: rerun with timestep zero to update KV cache using clean context
            context_timestep = torch.ones_like(timestep) * self.args.context_noise

            run_generator(
                denoised_pred,
                context_timestep,
                current_start_frame,
                current_num_frames,
            )

            if profile:
                block_end.record()
                torch.cuda.synchronize()
                block_time = block_start.elapsed_time(block_end)
                block_times.append(block_time)

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        if profile:
            # End diffusion timing and synchronize CUDA
            diffusion_end.record()
            torch.cuda.synchronize()
            diffusion_time = diffusion_start.elapsed_time(diffusion_end)
            init_time = init_start.elapsed_time(init_end)
            vae_start.record()
        if rectified_tf:
            mean = torch.load('laboratory/mean.pt').to(output.device)
            std = torch.load('laboratory/std.pt').to(output.device)
            noise = torch.randn_like(output).to(output.device)
            output -= mean

        # Record diffusion time (excluding VAE decode).
        if report_timing:
            torch.cuda.synchronize()
            self.last_generation_time = time.time() - self._gen_start_time

        # Step 4: Decode the output
        video = self.vae.decode_to_pixel(output, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)

        if profile:
            # End VAE timing and synchronize CUDA
            vae_end.record()
            torch.cuda.synchronize()
            vae_time = vae_start.elapsed_time(vae_end)
            total_time = init_time + diffusion_time + vae_time

            print("Profiling results:")
            print(f"  - Initialization/caching time: {init_time:.2f} ms ({100 * init_time / total_time:.2f}%)")
            print(f"  - Diffusion generation time: {diffusion_time:.2f} ms ({100 * diffusion_time / total_time:.2f}%)")
            for i, block_time in enumerate(block_times):
                print(f"    - Block {i} generation time: {block_time:.2f} ms ({100 * block_time / diffusion_time:.2f}% of diffusion)")
            print(f"  - VAE decoding time: {vae_time:.2f} ms ({100 * vae_time / total_time:.2f}%)")
            print(f"  - Total time: {total_time:.2f} ms")

        if return_latents:
            return video, output
        else:
            return video

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        """
        kv_cache1 = []
        if self.local_attn_size != -1:
            # Use the local attention size to compute the KV cache size
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            # Use the default KV cache size
            kv_cache_size = 32760

        for _ in range(self.num_transformer_blocks):
            kv_cache1.append({
                "k": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache

    def _initialize_paired_kv_cache(self, batch_size, dtype, device):
        """Create independent target/source 3D-attention caches per block.

        Cross-view attention is intentionally not cached.  Each branch owns its
        own temporal K/V tensors and cache cursors; the branches are joined only
        for the frame-wise SwiftCam attention inside the transformer block.
        """
        if self.local_attn_size != -1:
            kv_cache_size = self.local_attn_size * self.frame_seq_length
        else:
            kv_cache_size = 32760

        def new_branch_cache():
            return {
                "k": torch.zeros(
                    [batch_size, kv_cache_size, 12, 128],
                    dtype=dtype,
                    device=device,
                ),
                "v": torch.zeros(
                    [batch_size, kv_cache_size, 12, 128],
                    dtype=dtype,
                    device=device,
                ),
                "global_end_index": torch.zeros([1], dtype=torch.long, device=device),
                "local_end_index": torch.zeros([1], dtype=torch.long, device=device),
            }

        self.kv_cache1 = [
            {"target": new_branch_cache(), "source": new_branch_cache()}
            for _ in range(self.num_transformer_blocks)
        ]

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
