# Training Image LoRAs with Kohya_ss (sd-scripts) on a Rented Cloud GPU

Train SDXL and FLUX LoRAs with **Kohya_ss (`sd-scripts`)** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Base Model & Training Precision

| Base Model | Precision & Optimizations | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| SDXL 1.0 | BF16 + gradient checkpointing + 8-bit AdamW | ~12–16 GB | 24 GB |
| FLUX.1 Dev (LoRA) | FP8 base + BF16 LoRA + gradient checkpointing | ~16–22 GB | 24 GB |
| FLUX.1 Dev (LoRA, full BF16) | BF16 + gradient checkpointing | ~28–36 GB | 48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install sd-scripts

SSH into your CloudGPU instance and set up an isolated environment:

```bash
git clone https://github.com/kohya-ss/sd-scripts.git ~/sd-scripts
cd ~/sd-scripts
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install bitsandbytes xformers
```

Verify CUDA visibility:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Upload Your Dataset

From your local machine, copy your captioned image folder to the instance:

```bash
scp -r ./my_dataset root@<instance-ip>:~/datasets/my_dataset
```

A standard folder layout uses `<repeats>_<concept>` subfolders containing paired `.png`/`.jpg` and `.txt` caption files.

## 4. Launch SDXL LoRA Training

Run `accelerate launch` from `~/sd-scripts`:

```bash
accelerate launch --num_cpu_threads_per_process 4 sdxl_train_network.py \
  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" \
  --train_data_dir="$HOME/datasets/my_dataset" \
  --output_dir="$HOME/output/my_lora" \
  --output_name="my_sdxl_lora" \
  --save_model_as="safetensors" \
  --network_module="networks.lora" \
  --network_dim=16 \
  --network_alpha=16 \
  --resolution="1024,1024" \
  --train_batch_size=1 \
  --max_train_epochs=10 \
  --learning_rate=1e-4 \
  --optimizer_type="AdamW8bit" \
  --mixed_precision="bf16" \
  --gradient_checkpointing \
  --cache_latents \
  --xformers
```

## 5. Copy Weights Back & Clean Up

Download your trained `.safetensors` weights before terminating the instance:

```bash
scp root@<instance-ip>:~/output/my_lora/*.safetensors ./
```

Instance storage is erased on termination. Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your weights are copied — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
