<div align="center">

# SwiftCam: Retaking Dynamic Videos from One Moving View to Another

Bin Han<sup>1*</sup> &nbsp; Hanmo Zhang<sup>1*</sup> &nbsp; Yeying Jin<sup>2†</sup> &nbsp; Songhua Liu<sup>1†</sup><br>
<sup>1</sup> Shanghai Jiao Tong University &nbsp; <sup>2</sup> National University of Singapore

[![arXiv paper](https://img.shields.io/badge/%F0%9F%93%84-arXiv-red)](https://arxiv.org/abs/2612.32054)
[![Project Page](https://img.shields.io/badge/%F0%9F%8C%90-Project_Page-blue)](https://hanbin92381.github.io/SwiftCam/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow)](https://huggingface.co/hanbin92381/SwiftCam)
[![Datasets](https://img.shields.io/badge/%F0%9F%93%A6-Datasets-green)](https://huggingface.co/datasets/hanbin92381/SyncMotion)

</div>

SwiftCam enables camera-controlled video retaking in highly dynamic scenes through per-frame relative camera control and frame-wise cross-view attention enhanced by Patch-wise Projective Positional Encoding (P²-RoPE).

![A motorcycle filmed from the source camera and three synchronized SwiftCam viewpoints, alongside their relative camera paths.](assets/teaser.gif)

## Method Overview

[![SwiftCam architecture, patch-wise projective geometry, P²-RoPE attention and streaming adaptation](docs/media/method.png)](docs/media/method.png)

## Setup

### Environment

```bash
git clone https://github.com/hanbin92381/SwiftCam.git
cd SwiftCam

conda create -n swiftcam python=3.12 -y
conda activate swiftcam
conda install -c conda-forge ffmpeg -y

# Inference
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  transformers==4.51.3 accelerate==1.14.0 huggingface-hub==0.36.2 \
  modelscope==1.39.1 safetensors==0.8.0 einops==0.8.2 sentencepiece==0.2.2 \
  ftfy==6.3.1 regex==2026.7.19 numpy==1.26.4 pillow==12.3.0 \
  imageio==2.37.4 imageio-ffmpeg==0.6.0 tqdm==4.70.0 typing-extensions==4.16.0 \
  pytorch-lightning==2.6.5 av==13.1.0 diffusers==0.39.0 easydict==1.13 \
  omegaconf==2.3.1 opencv-python==4.11.0.86

# Additional dependencies for training and distillation (requires `nvcc`).
python -m pip install lightning==2.6.5 deepspeed==0.19.2 wandb==0.28.1 \
  lmdb==2.3.0 dashscope==1.26.4 qwen-vl-utils==0.0.14
```

### Model Weights

We provide two SwiftCam 1.3B adapters for bidirectional and streaming inference.

| Model | Backbone | Sampling steps | SwiftCam adapter |
| --- | --- | ---: | --- |
| Bidirectional | [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | 20 | [`swiftcam.ckpt`](https://huggingface.co/hanbin92381/SwiftCam/blob/main/swiftcam.ckpt) |
| Streaming | [Causal Forcing](https://huggingface.co/zhuhz22/Causal-Forcing/blob/main/chunkwise/causal_forcing.pt) | 4 | [`swiftcam-causal-4step.pt`](https://huggingface.co/hanbin92381/SwiftCam/blob/main/swiftcam-causal-4step.pt) |

```bash
# Wan2.1 (streaming uses its text encoder and VAE)
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir models/pretrained/Wan-AI/Wan2.1-T2V-1.3B

# Bidirectional
hf download hanbin92381/SwiftCam swiftcam.ckpt --local-dir models/SwiftCam

# Optional: Streaming
ln -s ../../models/pretrained/Wan-AI/Wan2.1-T2V-1.3B causal_forcing_distill/wan_models/
hf download zhuhz22/Causal-Forcing chunkwise/causal_forcing.pt --local-dir causal_forcing_distill/checkpoints
hf download hanbin92381/SwiftCam swiftcam-causal-4step.pt --local-dir models/SwiftCam

# Optional: Streaming training only
hf download zhuhz22/Causal-Forcing chunkwise/ar_diffusion.pt --local-dir causal_forcing_distill/checkpoints
```

## Inference

Run the seven examples or specify a single video. Add `--streaming` to either command for four-step streaming inference.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/inference.sh

# Single video
CUDA_VISIBLE_DEVICES=0 bash scripts/inference.sh \
  --video sample_data/videos/motor/video.mp4 \
  --prompt "A motorcyclist dressed in black riding gear and a full-face helmet is riding a black sport motorcycle at high speed along a winding mountain road. The road is surrounded by rocky slopes, tall green trees, and distant mountains. A metal guardrail runs along the side of the road. The sky is bright and partly cloudy, indicating a clear daytime setting." \
  --camera sample_data/cameras/arc_right.json \
  --output output/motor_right.mp4
```

By default, generated videos are saved to `output/bidirectional/<timestamp>/` or `output/streaming/<timestamp>/`.

## Training

### Data Preparation

**[MultiCamVideo](https://huggingface.co/datasets/KlingTeam/MultiCamVideo-Dataset)** (333 GB). Extract the split archive with GNU tar and gzip.

```bash
MC_DIR=datasets/KlingTeam/MultiCamVideo-Dataset
hf download KlingTeam/MultiCamVideo-Dataset --repo-type dataset --local-dir "$MC_DIR"
cat "$MC_DIR"/MultiCamVideo-Dataset.part* | tar -xzf - -C "$MC_DIR"
```

**[SyncMotion](https://huggingface.co/datasets/hanbin92381/SyncMotion)**. Keep all views of an event in the same split.

```bash
hf download hanbin92381/SyncMotion --repo-type dataset --local-dir datasets/SyncMotion
```

**Dataset layout**

```text
datasets/
├── KlingTeam/MultiCamVideo-Dataset/MultiCamVideo-Dataset/
│   └── train/
└── SyncMotion/
    ├── manifest.csv
    └── samples/
```

### Preprocessing

Use `CUDA_VISIBLE_DEVICES` to select GPUs for preprocessing and training.

**MultiCamVideo captions.** Choose one of the following options to build `metadata_multicam_train.csv`.

Use the [provided captions](assets/multicam_captions.tar.zst) (requires zstd).

```bash
MC_ROOT=datasets/KlingTeam/MultiCamVideo-Dataset/MultiCamVideo-Dataset
tar --zstd -xf assets/multicam_captions.tar.zst -C "$MC_ROOT"
python preprocess/multicam/build_metadata.py --dataset_root "$MC_ROOT"
```

Alternatively, generate missing captions with [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct). Existing captions are preserved.

```bash
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/multicam/preprocess.sh
```

**Tensor caching.** Cache Wan video latents and text embeddings. Each cache file is saved alongside its source video with the suffix `.tensors.pth` (e.g., `video.mp4.tensors.pth`). Rerunning the script skips completed videos.

```bash
# MultiCamVideo (~1.14 TB of cache)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/multicam/cache.sh

# SyncMotion (~355 GB of cache)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/syncmotion/cache.sh
```

### Bidirectional Training

Edit the training settings in each `train_1.3b.sh`. Add `--use_wandb` to the Python command to enable Weights & Biases. Checkpoints are saved to `models/train/<project>/<timestamp>/checkpoints/`.

**1. Train on MultiCamVideo** for 5,000 steps from Wan2.1.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/multicam/train_1.3b.sh
```

**2. Fine-tune on SyncMotion** for 10,000 steps. In `scripts/syncmotion/train_1.3b.sh`, replace `<timestamp>` in `RESUME` with the MultiCamVideo run directory name to load `step5000.ckpt`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/syncmotion/train_1.3b.sh
```

### Streaming Training

Use the final SyncMotion checkpoint (`step10000.ckpt`). In `causal_forcing_distill/configs/swiftcam_stage*.yaml`, replace `<timestamp>` with the SyncMotion run directory name.

**Stage 1. Causal adaptation (5,000 steps).**

```bash
cd causal_forcing_distill
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_swiftcam_stage1_tf.sh
```

> On RTX PRO 6000 Blackwell, prefix the Stage 1 command with `TORCHINDUCTOR_MAX_AUTOTUNE=1` to avoid a Triton shared memory error.

**Stage 3. Four-step distillation (2,000 steps).** This corresponds to Stage 2 in panel (d) of the overview. In `configs/swiftcam_stage3_dmd_chunkwise.yaml`, replace `<stage1-run>` with the Stage 1 run directory name under `logs/`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_swiftcam_stage3_dmd.sh
```

The final streaming adapter is saved to `logs/<run>/checkpoint_model_002000/adapter.pt`. For inference, run `scripts/inference.sh` from the repository root with `--streaming --checkpoint PATH`.

## Acknowledgements

Built on [Wan2.1](https://github.com/Wan-Video/Wan2.1), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and [Causal Forcing](https://github.com/thu-ml/Causal-Forcing). We also thank the authors of [ReCamMaster](https://github.com/KlingAIResearch/ReCamMaster), [ReDirector](https://github.com/byeongjun-park/ReDirector), [InfCam](https://emjay73.github.io/InfCam/), [ReRoPE](https://sisyphe-lee.github.io/ReRoPE/), [PRoPE](https://github.com/liruilong940607/prope) and [UCPE](https://github.com/chengzhag/UCPE).

The SwiftCam code is licensed under the [Apache License 2.0](LICENSE).

## Citation

```bibtex
@article{han2026swiftcam,
  title = {{SwiftCam}: Retaking Dynamic Videos from One Moving View to Another},
  author = {Han, Bin and Zhang, Hanmo and Jin, Yeying and Liu, Songhua},
  journal = {arXiv preprint arXiv:2612.32054},
  year = {2026}
}
```
