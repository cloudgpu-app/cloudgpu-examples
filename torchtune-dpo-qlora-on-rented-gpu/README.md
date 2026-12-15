# torchtune QLoRA DPO Alignment on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

`torchtune` ships native PyTorch DPO recipes (`lora_dpo_single_device` and `lora_dpo_distributed`) with NF4 QLoRA and activation checkpointing, giving you a clean YAML-driven preference alignment workflow without heavy wrapper abstractions.

## 1. VRAM Planning

| Model size | Recipe & precision | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM (2K context) | `lora_dpo_single_device` + NF4 QLoRA + activation checkpointing | 16–24 GB | Set `batch_size: 2` and `gradient_accumulation_steps: 4` |
| 14B LLM (2K context) | `lora_dpo_single_device` + NF4 QLoRA + `optimizer_in_bwd: True` | 24–48 GB | `optimizer_in_bwd` reduces peak gradient memory |
| 32B+ LLM | `lora_dpo_distributed` (FSDP across 2x–4x GPUs) | 48–80 GB / GPU | Use multi-GPU FSDP for larger models |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchao torchtune
```

Verify CUDA visibility and the `tune` CLI:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
tune ls | grep dpo
```

## 3. Download Base Weights and Copy the Recipe

Download a supported base checkpoint into `./models/qwen25-7b`:

```bash
tune download Qwen/Qwen2.5-7B-Instruct \
  --output-dir ./models/qwen25-7b
```

Copy a built-in QLoRA DPO config as your starting template:

```bash
tune cp llama3_1/8B_qlora_dpo_single_device ./dpo_config.yaml
```

## 4. Prepare Preference Dataset & Update `dpo_config.yaml`

Prepare a local JSONL file (`data/dpo_pairs.jsonl`) with `chosen` and `rejected` message lists:

```json
{"chosen": [{"role": "user", "content": "How do I cap KV cache usage in vLLM?"}, {"role": "assistant", "content": "Lower --max-model-len and --gpu-memory-utilization, or enable --kv-cache-dtype fp8."}], "rejected": [{"role": "user", "content": "How do I cap KV cache usage in vLLM?"}, {"role": "assistant", "content": "Increase --max-num-seqs as high as possible."}]}
```

Key fields to point to your local checkpoint and dataset in `dpo_config.yaml`:

```yaml
checkpointer:
  _component_: torchtune.training.FullModelHFCheckpointer
  checkpoint_dir: ./models/qwen25-7b
  output_dir: ./outputs/torchtune-dpo
  model_type: QWEN2

dataset:
  _component_: torchtune.datasets.preference_dataset
  source: json
  data_files: ./data/dpo_pairs.jsonl
  split: train
  column_map:
    chosen: chosen
    rejected: rejected

loss:
  _component_: torchtune.rlhf.loss.DPOLoss
  beta: 0.1

batch_size: 2
gradient_accumulation_steps: 4
epochs: 1
optimizer:
  _component_: torch.optim.AdamW
  lr: 5e-6
optimizer_in_bwd: True
enable_activation_checkpointing: True
dtype: bf16
```

## 5. Run in `tmux` and Monitor

```bash
tmux new -s torchtune-dpo
source .venv/bin/activate
tune run lora_dpo_single_device --config ./dpo_config.yaml
```

Monitor VRAM and GPU utilization in another terminal:

```bash
watch -n 2 nvidia-smi
```

## 6. Download the Trained Adapter

Copy the saved adapter checkpoint off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/outputs/torchtune-dpo ./torchtune_dpo_out
```

## 7. Common Pitfalls

- **OOM during backward pass**: Enable both `enable_activation_checkpointing: True` and `optimizer_in_bwd: True`, and lower `batch_size` to `1`.
- **Learning rate too aggressive**: Keep DPO learning rate around `2e-6`–`5e-6` (much lower than SFT) and monitor `rewards/margins` in logs.
- **Mismatched `model_type`**: Make sure `checkpointer.model_type` matches your downloaded checkpoint architecture (`QWEN2`, `LLAMA3`, `MISTRAL`, etc.).

## 8. Clean Up

Once your checkpoints are downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
