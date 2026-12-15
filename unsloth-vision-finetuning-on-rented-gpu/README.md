# Unsloth Vision-Language Fine-Tuning on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

Fine-tuning a vision-language model (VLM) for structured OCR, invoice extraction, chart reading, or visual QA can run on a single rented GPU using Unsloth's `FastVisionModel`, 4-bit QLoRA, and `UnslothVisionDataCollator`.

## 1. VRAM Planning

| VLM size | Fine-tuning config | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B VLM (e.g. Qwen2.5-VL-7B, 4-bit QLoRA) | Vision + language LoRA, `batch_size=2` | 16–24 GB | Cap max image pixels to avoid VRAM spikes on high-res scans |
| 11B–12B VLM (4-bit QLoRA) | Vision + language LoRA, `batch_size=1–2` | 24–48 GB | Keep `use_gradient_checkpointing="unsloth"` enabled |
| 32B+ VLM (4-bit QLoRA) | Vision + language LoRA | 48–80 GB | Recommended for high-resolution multi-image samples |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "unsloth[colab-new]" trl datasets accelerate bitsandbytes pillow qwen-vl-utils
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Dataset Format (`vision_train.jsonl`)

Store images locally (for example under `images/`) and create a JSONL manifest where each row contains `image`, `instruction`, and `answer`:

```json
{"image": "images/receipt_001.png", "instruction": "Extract vendor, date, and total as JSON.", "answer": "{\"vendor\": \"Acme Hardware\", \"date\": \"2026-11-04\", \"total\": \"42.80\"}"}
```

## 4. Training Script (`train_vlm.py`)

```python
import json
from PIL import Image
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit"

model, tokenizer = FastVisionModel.from_pretrained(
    MODEL_NAME,
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth",
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=True,
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    random_state=42,
)

def load_samples(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            img = Image.open(item["image"]).convert("RGB")
            img.thumbnail((1024, 1024))
            rows.append({
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": item["instruction"]},
                            {"type": "image", "image": img},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": item["answer"]}],
                    },
                ]
            })
    return rows

train_data = load_samples("vision_train.jsonl")

FastVisionModel.for_training(model)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=UnslothVisionDataCollator(model, tokenizer),
    train_dataset=train_data,
    args=SFTConfig(
        output_dir="outputs/vlm-lora",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=2,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=2048,
        report_to="none",
    ),
)

trainer.train()
model.save_pretrained("outputs/vlm-lora/final_adapter")
tokenizer.save_pretrained("outputs/vlm-lora/final_adapter")
```

## 5. Run in `tmux` and Monitor

```bash
tmux new -s unsloth-vlm
source .venv/bin/activate
python3 train_vlm.py
```

Watch GPU memory and utilization in another terminal:

```bash
watch -n 2 nvidia-smi
```

## 6. Download the Trained Adapter

Copy the LoRA adapter off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/outputs/vlm-lora/final_adapter ./vlm_lora
```

## 7. Common Pitfalls

- **Sudden OOM on one sample**: High-resolution images produce thousands of visual tokens. Always resize inputs (for example `img.thumbnail((1024, 1024))`) before feeding them to the vision encoder.
- **Missing `remove_unused_columns=False`**: `SFTTrainer` drops the `messages` column unless `remove_unused_columns=False` and `dataset_kwargs={"skip_prepare_dataset": True}` are set.
- **Slow CPU image decoding**: Pre-resize large PNG/TIFF scans once before starting training so the GPU does not stall waiting on PIL.

## 8. Clean Up

Once your adapter is downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
