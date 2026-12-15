# Musubi Tuner Wan Video LoRA Training on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

`musubi-tuner` trains LoRA adapters for Wan 2.1 / Wan 2.2 video models by pre-caching VAE latents and T5 text embeddings on disk, then training the DiT with FP8 base weights and optional block swapping so a 14B video model can be fine-tuned on a single rented GPU.

## 1. VRAM Planning

| Training target | Precision & memory flags | Typical VRAM | Notes |
| --- | --- | --- | --- |
| Wan 2.1 1.3B LoRA (480p clips) | `bf16` + gradient checkpointing | 16–24 GB | Fast iteration for style/motion tests |
| Wan 2.1 / 2.2 14B LoRA (480p clips) | `--fp8_base` + `--blocks_to_swap 20` | 24 GB | Block swap offloads DiT blocks to system RAM |
| Wan 2.1 / 2.2 14B LoRA (480p–720p clips) | `--fp8_base` + `--blocks_to_swap 0` | 48–80 GB | Higher step throughput without PCIe swap overhead |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
git clone https://github.com/kohya-ss/musubi-tuner.git
cd musubi-tuner

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
pip install ascii-magic matplotlib protobuf
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Dataset Configuration (`dataset.toml`)

Organize short video clips (`.mp4`) or still frames (`.png`/`.jpg`) with matching `.txt` captions:

```text
data/motion_clips/
├── clip_001.mp4
├── clip_001.txt
├── clip_002.mp4
└── clip_002.txt
```

Create `dataset.toml`:

```toml
[general]
resolution = [832, 480]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = false

[[datasets]]
video_directory = "data/motion_clips"
cache_directory = "cache/motion_clips"
target_frames = [1, 25, 45]
frame_extraction = "head"
num_repeats = 2
```

> Note: Keep `target_frames` values of the form `4*N + 1` (such as `1`, `25`, `45`, `81`) to match Wan's temporal VAE stride.

## 4. Pre-Cache VAE Latents and Text Embeddings

Pre-computing latents and T5 embeddings lets the training script skip loading the VAE and T5 encoder during the DiT loop:

```bash
source .venv/bin/activate

# 1. Cache video latents
python3 src/musubi_tuner/wan_cache_latents.py \
  --dataset_config dataset.toml \
  --vae models/Wan2.1_VAE.pth

# 2. Cache T5 text embeddings
python3 src/musubi_tuner/wan_cache_text_encoder_outputs.py \
  --dataset_config dataset.toml \
  --t5 models/models_t5_umt5-xxl-enc-bf16.pth \
  --batch_size 16
```

## 5. Run LoRA Training in `tmux`

Start a persistent session so an SSH disconnect will not interrupt training:

```bash
tmux new -s musubi
source .venv/bin/activate

accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
  src/musubi_tuner/wan_train_network.py \
  --task t2v-14B \
  --dit models/wan2.1_t2v_14B_bf16.safetensors \
  --dataset_config dataset.toml \
  --sdpa \
  --mixed_precision bf16 \
  --fp8_base \
  --optimizer_type adamw8bit \
  --learning_rate 2e-4 \
  --gradient_checkpointing \
  --max_data_loader_n_workers 2 \
  --persistent_data_loader_workers \
  --network_module networks.lora_wan \
  --network_dim 16 \
  --timestep_sampling shift \
  --discrete_flow_shift 3.0 \
  --max_train_epochs 16 \
  --save_every_n_epochs 4 \
  --blocks_to_swap 20 \
  --seed 42 \
  --output_dir output/wan-lora-motion \
  --output_name wan_motion_lora
```

> Tip: On a 48 GB or 80 GB GPU, reduce `--blocks_to_swap` to `0` for faster step times. For Wan 2.1 1.3B, change `--task` to `t2v-1.3B` and point `--dit` to the 1.3B checkpoint.

Monitor GPU memory and utilization in another shell:

```bash
watch -n 2 nvidia-smi
```

## 6. Download the Trained LoRA

Copy the saved `.safetensors` adapter to your local machine before destroying the instance:

```bash
scp -P <SSH_PORT> root@<INSTANCE_IP>:~/musubi-tuner/output/wan-lora-motion/wan_motion_lora.safetensors ./
```

## 7. Common Pitfalls

- **CUDA OOM at step 1**: Increase `--blocks_to_swap` (for example from `20` to `30` on 24 GB GPUs) or shorten the largest entry in `target_frames` (for example `45` instead of `81`).
- **Caption edits not taking effect**: Re-run `wan_cache_text_encoder_outputs.py` after changing any `.txt` caption file; otherwise training reads the old cached `.safetensors` embeddings.
- **Slow dataloader stalls**: Keep `--max_data_loader_n_workers 2` and `--persistent_data_loader_workers` enabled so cached latents stream smoothly without CPU contention.

## 8. Clean Up

After verifying and downloading your `.safetensors` LoRA file, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
