# Unsloth Long-Context Fine-Tuning (16K–64K) on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

Long-context fine-tuning (16K–64K tokens for full-file code review, legal contracts, or multi-document RAG synthesis) is usually bottlenecked by activation memory rather than model weights. Unsloth's `use_gradient_checkpointing="unsloth"` offloads intermediate activations and enables 4-bit QLoRA long-context training on a single rented GPU.

## 1. VRAM Planning

| Model size & context length | Fine-tuning config | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–8B LLM @ 16K context | 4-bit QLoRA + `use_gradient_checkpointing="unsloth"`, `batch_size=1` | 16–24 GB | Use `gradient_accumulation_steps=8` for stable updates |
| 7B–8B LLM @ 32K–64K context | 4-bit QLoRA + `use_gradient_checkpointing="unsloth"`, `batch_size=1` | 24–48 GB | Keep `packing=False` if samples already fill the context window |
| 14B LLM @ 32K context | 4-bit QLoRA + `use_gradient_checkpointing="unsloth"`, `batch_size=1` | 48–80 GB | Recommended for long-document reasoning datasets |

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

## 3. Dataset Format (`long_context.jsonl`)

Prepare a JSONL file where each row has a `text` field formatted with your target model's chat template (or `messages` for `apply_chat_template`):

```json
{"text": "<|im_start|>user\nReview the following specification and list all edge cases...\n<|im_end|>\n<|im_start|>assistant\n1. Timeout handling...\n<|im_end|>"}
```

## 4. Long-Context Training Script (`train_long_ctx.py`)

```python
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
MAX_SEQ_LEN = 32768  # 32K context; Unsloth handles RoPE scaling automatically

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

dataset = load_dataset("json", data_files="long_context.jsonl", split="train")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir="outputs/long-ctx-32k",
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=20,
        num_train_epochs=1,
        learning_rate=1e-4,
        bf16=True,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        packing=False,
        save_strategy="steps",
        save_steps=50,
        report_to="none",
    ),
)

trainer.train()
model.save_pretrained("outputs/long-ctx-32k/final_lora")
tokenizer.save_pretrained("outputs/long-ctx-32k/final_lora")
```

## 5. Run in `tmux` and Monitor

```bash
tmux new -s unsloth-longctx
source .venv/bin/activate
python3 train_long_ctx.py
```

Watch GPU memory and utilization in another terminal:

```bash
watch -n 2 nvidia-smi
```

## 6. Download the Trained LoRA

Copy the adapter off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/outputs/long-ctx-32k/final_lora ./long_ctx_lora
```

## 7. Common Pitfalls

- **OOM on the longest sample**: Sort or inspect your dataset's token length distribution first (`max_tokens`) and filter or truncate outliers above `MAX_SEQ_LEN`.
- **Using `use_gradient_checkpointing=True` instead of `"unsloth"`**: Standard PyTorch checkpointing keeps more activations on GPU; `"unsloth"` offloads them to host RAM and is required for 32K–64K runs on 24–48 GB GPUs.
- **Unstable loss with `batch_size=1`**: Pair `per_device_train_batch_size=1` with `gradient_accumulation_steps=8` (or `16`) and a lower learning rate (`1e-4` or `5e-5`).

## 8. Clean Up

Once your LoRA adapter is downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
