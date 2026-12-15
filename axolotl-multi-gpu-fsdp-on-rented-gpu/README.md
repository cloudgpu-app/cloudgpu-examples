# Axolotl Multi-GPU FSDP Fine-Tuning on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any multi-GPU Linux instance with CUDA, NCCL, and PyTorch.

When a model or sequence length outgrows a single GPU, PyTorch FSDP (`FULL_SHARD`) in Axolotl shards parameters, gradients, and optimizer states across 2–8 GPUs without requiring DeepSpeed config boilerplate.

## 1. VRAM Planning

| Model size & mode | Multi-GPU FSDP setup | Typical per-GPU VRAM | Notes |
| --- | --- | --- | --- |
| 14B–32B QLoRA (`fsdp_full_shard`) | 2x–4x 24 GB GPUs | 18–22 GB / GPU | Use `fsdp_cpu_ram_efficient_loading: true` so rank 0 does not OOM host RAM |
| 32B Full BF16 SFT | 4x–8x 80 GB GPUs | 60–75 GB / GPU | Enable `flash_attention: true` and `gradient_checkpointing: true` |
| 70B QLoRA (`fsdp_full_shard`) | 4x 48 GB or 2x–4x 80 GB GPUs | 36–60 GB / GPU | Pair with `sample_packing: true` for high token throughput |

Check current multi-GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "axolotl[flash-attn]" accelerate bitsandbytes
```

Verify all GPUs and NCCL visibility:

```bash
nvidia-smi --list-gpus
python3 -c "import torch; print('GPUs:', torch.cuda.device_count(), 'NCCL:', torch.distributed.is_nccl_available())"
```

## 3. FSDP Training Config (`fsdp_qlora.yml`)

Create `fsdp_qlora.yml` for a 2x–4x GPU QLoRA run with FSDP:

```yaml
base_model: Qwen/Qwen2.5-32B-Instruct
load_in_4bit: true
adapter: qlora
lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target_linear: true

datasets:
  - path: data/train.jsonl
    type: chat_template
    field_messages: messages

sequence_len: 4096
sample_packing: true
pad_to_sequence_len: true

micro_batch_size: 1
gradient_accumulation_steps: 4
num_epochs: 2
optimizer: adamw_torch
lr_scheduler: cosine
learning_rate: 1.5e-4
warmup_ratio: 0.05

bf16: auto
tf32: false
flash_attention: true
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

fsdp:
  - full_shard
  - auto_wrap
fsdp_config:
  fsdp_offload_params: false
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_transformer_layer_cls_to_wrap: Qwen2DecoderLayer
  fsdp_cpu_ram_efficient_loading: true
  fsdp_sync_module_states: true

output_dir: ./outputs/qwen25-32b-fsdp-qlora
saves_per_epoch: 1
logging_steps: 5
```

## 4. Launch Multi-GPU Training in `tmux`

Run `axolotl train` inside `tmux` so an SSH disconnect does not interrupt the job:

```bash
tmux new -s axolotl-fsdp
source .venv/bin/activate
export NCCL_ASYNC_ERROR_HANDLING=1
axolotl train fsdp_qlora.yml
```

Monitor all GPUs in a second terminal:

```bash
watch -n 2 nvidia-smi
```

## 5. Merge and Download the Adapter

After training completes, copy the final LoRA adapter off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/outputs/qwen25-32b-fsdp-qlora ./fsdp_qlora
```

## 6. Common Pitfalls

- **Wrong `fsdp_transformer_layer_cls_to_wrap`**: Match the decoder layer class name to your base model architecture (for example `Qwen2DecoderLayer`, `LlamaDecoderLayer`, or `MistralDecoderLayer`), otherwise FSDP will not shard transformer blocks evenly.
- **Host RAM OOM at rank 0 startup**: Keep `fsdp_cpu_ram_efficient_loading: true` and `fsdp_sync_module_states: true` so weights are loaded once and broadcast across ranks.
- **NCCL hang on PCIe-only nodes**: If `nvidia-smi topo -m` shows no NVLink and collective ops stall, test with `export NCCL_P2P_DISABLE=1` before restarting.

## 7. Clean Up

Once your checkpoints or LoRA adapters are downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
