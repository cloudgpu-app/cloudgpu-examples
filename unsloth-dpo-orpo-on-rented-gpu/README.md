# Unsloth DPO & ORPO Preference Alignment on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

Preference tuning with Direct Preference Optimization (DPO) or Odds Ratio Preference Optimization (ORPO) steers an instruction-tuned LLM toward preferred responses using `(prompt, chosen, rejected)` triples. Unsloth's `PatchDPOTrainer()` and 4-bit QLoRA keep both the policy and reference pass inside a single rented GPU.

## 1. VRAM Planning

| Model size | Method & precision | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM (2K–4K max length) | 4-bit QLoRA + `PatchDPOTrainer()` | 16–24 GB | Fits on a single 24 GB GPU with `per_device_train_batch_size=2` |
| 14B LLM (2K–4K max length) | 4-bit QLoRA + gradient checkpointing (`unsloth`) | 24–48 GB | Use `optim="adamw_8bit"` and `max_prompt_length=1024` |
| 32B LLM (2K max length) | 4-bit QLoRA + gradient checkpointing (`unsloth`) | 48–80 GB | Recommended for larger preference datasets |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "unsloth[colab-new]" trl datasets accelerate bitsandbytes
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Dataset Format (`preferences.jsonl`)

Prepare a JSONL file with `prompt`, `chosen`, and `rejected` fields:

```json
{"prompt": "Explain why KV cache grows with context length.", "chosen": "Each token stores key and value tensors across every layer and attention head, so KV cache memory scales linearly with sequence length and batch size.", "rejected": "KV cache gets bigger because models use more parameters when prompts are longer."}
```

## 4. DPO Training Script (`train_dpo.py`)

```python
from datasets import load_dataset
from unsloth import FastLanguageModel, PatchDPOTrainer
from trl import DPOConfig, DPOTrainer

PatchDPOTrainer()

MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

dataset = load_dataset("json", data_files="preferences.jsonl", split="train")

dpo_args = DPOConfig(
    output_dir="outputs/dpo-qwen25-7b",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_ratio=0.1,
    num_train_epochs=1,
    learning_rate=5e-6,
    bf16=True,
    logging_steps=5,
    optim="adamw_8bit",
    beta=0.1,
    max_length=MAX_SEQ_LEN,
    max_prompt_length=1024,
    save_strategy="steps",
    save_steps=100,
    report_to="none",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=dpo_args,
    train_dataset=dataset,
    processing_class=tokenizer,
)

trainer.train()
model.save_pretrained("outputs/dpo-qwen25-7b/final_lora")
tokenizer.save_pretrained("outputs/dpo-qwen25-7b/final_lora")
```

> Switching to ORPO: replace `DPOConfig` / `DPOTrainer` with `ORPOConfig` / `ORPOTrainer` from `trl` (remove `ref_model=None`, set `beta=0.1` for the odds-ratio weight). ORPO merges SFT and preference alignment into a single stage without a reference pass.

## 5. Run in `tmux` and Monitor

```bash
tmux new -s unsloth-dpo
source .venv/bin/activate
python3 train_dpo.py
```

Watch GPU memory and utilization in another terminal:

```bash
watch -n 2 nvidia-smi
```

## 6. Export Adapter or Merged Weights

Save only the LoRA adapter (`outputs/dpo-qwen25-7b/final_lora`), or merge to 16-bit / GGUF before downloading:

```python
model.save_pretrained_merged("outputs/dpo-merged-16bit", tokenizer, save_method="merged_16bit")
```

Copy artifacts off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/outputs/dpo-qwen25-7b/final_lora ./dpo_lora
```

## 7. Common Pitfalls

- **Reward margin collapses or loss goes to `NaN`**: Lower `learning_rate` to `2e-6`–`5e-6` (DPO is much more sensitive to learning rate than SFT) and keep `beta` around `0.1`.
- **OOM on long preference pairs**: Trim `max_prompt_length` to `1024` and `max_length` to `2048`, and keep `use_gradient_checkpointing="unsloth"`.
- **Forgot `PatchDPOTrainer()`**: Call `PatchDPOTrainer()` before constructing `DPOTrainer` so Unsloth's memory-efficient DPO forward pass is active.

## 8. Clean Up

Once your LoRA adapter or merged checkpoint is downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
