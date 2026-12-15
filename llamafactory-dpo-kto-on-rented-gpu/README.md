# LLaMA-Factory DPO & KTO Preference Alignment on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

LLaMA-Factory supports YAML-driven Direct Preference Optimization (`stage: dpo`) and Kahneman-Tversky Optimization (`stage: kto`, for binary thumbs-up/thumbs-down feedback) with QLoRA so you can align an instruction-tuned model on a single rented GPU without writing custom trainer code.

## 1. VRAM Planning

| Model size | Method & precision | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM (2K cutoff) | 4-bit QLoRA (`quantization_bit: 4`) + `bf16: true` | 16–24 GB | Fits on a single 24 GB GPU with `per_device_train_batch_size: 1` |
| 14B LLM (2K cutoff) | 4-bit QLoRA + `gradient_checkpointing: true` | 24–48 GB | Use `pref_beta: 0.1` and `pref_loss: sigmoid` |
| 32B LLM (2K cutoff) | 4-bit QLoRA + `bf16: true` | 48–80 GB | Comfortable headroom for longer preference pairs |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[torch,metrics,bitsandbytes]"
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Dataset Registration

Place your DPO preference JSON file at `data/my_dpo.json` using Alpaca ranking format:

```json
[
  {
    "instruction": "How do I prevent OOM during vLLM serving?",
    "input": "",
    "chosen": "Lower --max-model-len and --gpu-memory-utilization (for example 0.85), or switch to FP8/AWQ weights.",
    "rejected": "Just increase the batch size until it works."
  }
]
```

Register it in `data/dataset_info.json`:

```json
"my_dpo": {
  "file_name": "my_dpo.json",
  "ranking": true,
  "columns": {
    "prompt": "instruction",
    "query": "input",
    "chosen": "chosen",
    "rejected": "rejected"
  }
}
```

## 4. DPO YAML Config (`dpo_qlora.yaml`)

```yaml
### model
model_name_or_path: Qwen/Qwen2.5-7B-Instruct
quantization_bit: 4
quantization_method: bnb

### method
stage: dpo
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all
pref_beta: 0.1
pref_loss: sigmoid

### dataset
dataset: my_dpo
template: qwen
cutoff_len: 2048
preprocessing_num_workers: 4

### output
output_dir: saves/qwen25-7b/lora/dpo
logging_steps: 10
save_steps: 200
plot_loss: true
overwrite_output_dir: true

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
```

> Switching to KTO (binary feedback without paired responses): change `stage: kto`, provide a dataset with a boolean `kto_tag` column, and set `kto_chosen_weight: 1.0` / `kto_rejected_weight: 1.0`.

## 5. Run in `tmux` and Monitor

```bash
tmux new -s lf-dpo
source .venv/bin/activate
llamafactory-cli train dpo_qlora.yaml
```

Monitor GPU utilization and VRAM in another terminal:

```bash
watch -n 2 nvidia-smi
```

## 6. Download the Trained LoRA

Copy the adapter off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/LLaMA-Factory/saves/qwen25-7b/lora/dpo ./lf_dpo_lora
```

## 7. Common Pitfalls

- **Learning rate too high**: DPO typically needs `2e-6` to `1e-5` (about 10–20x lower than SFT); higher rates cause reward margins to diverge.
- **Template mismatch**: Ensure `template:` matches the base model (`qwen`, `llama3`, `mistral`, etc.), or the model will see malformed turn delimiters.
- **Resuming from an SFT LoRA**: Pass `adapter_name_or_path: saves/qwen25-7b/lora/sft` and `create_new_adapter: true` if you want to stack DPO on top of an existing SFT adapter.

## 8. Clean Up

Once your LoRA adapter is downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
