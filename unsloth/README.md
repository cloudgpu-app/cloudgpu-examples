# Running Unsloth QLoRA Fine-Tuning on CloudGPU

We're the CloudGPU team. This guide shows how to run [Unsloth](https://github.com/unslothai/unsloth) 4-bit QLoRA fine-tuning on a rented CloudGPU instance, estimate VRAM before launching, and export the fine-tuned model to GGUF or vLLM.

- GPU VRAM calculator (inference, LoRA, QLoRA & full fine-tuning): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- LoRA fine-tuning GPU rental: [Rent GPU for LoRA Fine-Tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Launch a GPU

Check how much VRAM your base model, 4-bit quantization, sequence length, and batch size require using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

Browse live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install Unsloth

SSH into your CloudGPU instance and install Unsloth:

```bash
pip install -U unsloth
```

Verify CUDA and PyTorch:

```bash
nvidia-smi
python -c "import torch, unsloth; print(torch.__version__, torch.cuda.is_available())"
```

## Step 3: Run a Minimal 4-Bit QLoRA SFT Script

Save as `train_unsloth.py`:

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

max_seq_length = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-8B-unsloth-bnb-4bit",
    max_seq_length=max_seq_length,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

dataset = load_dataset("yahma/alpaca-cleaned", split="train[:500]")

def format_prompt(example):
    text = f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"
    return {"text": text}

dataset = dataset.map(format_prompt)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        output_dir="outputs/qwen3-8b-qlora",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=60,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        optim="adamw_8bit",
        max_length=max_seq_length,
        dataset_text_field="text",
    ),
)

trainer.train()
model.save_pretrained("outputs/qwen3-8b-qlora/adapter")
tokenizer.save_pretrained("outputs/qwen3-8b-qlora/adapter")
```

Run training:

```bash
python train_unsloth.py
```

## Step 4: Export for Serving

Export merged 16-bit weights for [vLLM](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or GGUF for [Ollama](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4):

```python
# Merged 16-bit weights for vLLM
model.save_pretrained_merged("outputs/qwen3-8b-merged", tokenizer, save_method="merged_16bit")

# Or GGUF for Ollama / llama.cpp
model.save_pretrained_gguf("outputs/qwen3-8b-gguf", tokenizer, quantization_method="q4_k_m")
```

## Notes

- Upload checkpoints or merged weights to Hugging Face or persistent storage before destroying the instance.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
