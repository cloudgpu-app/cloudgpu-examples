# Train Reasoning Models with Unsloth GRPO on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**GRPO (Group Relative Policy Optimization)** trains LLMs to produce step-by-step reasoning using verifiable reward functions instead of a separate critic model. Unsloth combines 4-bit QLoRA with vLLM-backed rollout generation so you can run GRPO fine-tuning on a single rented GPU.

---

## 1. GPU & VRAM Requirements

GRPO holds the policy model, LoRA adapters, optimizer states, and a group of generated rollouts (`num_generations`) in VRAM at the same time.

| Base Model | Training Mode | Suggested GPU |
| :--- | :---: | :--- |
| 3B – 7B | 4-bit QLoRA + GRPO (`num_generations=4..8`) | Single 24 GB GPU (e.g., RTX 4090) |
| 14B | 4-bit QLoRA + GRPO | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 32B | 4-bit QLoRA + GRPO | Single 80 GB GPU (H100) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install unsloth vllm trl datasets
```

---

## 3. Minimal GRPO Training Script (`train_grpo.py`)

```python
import re
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import GRPOConfig, GRPOTrainer

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MAX_SEQ_LEN = 2048

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    load_in_4bit=True,
    fast_inference=True,
    gpu_memory_utilization=0.6,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

SYSTEM_PROMPT = (
    "Respond in the following format:\n"
    "<reasoning>\n...\n</reasoning>\n"
    "<answer>\n...\n</answer>"
)

def format_example(ex):
    answer = ex["answer"].split("####")[-1].strip()
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["question"]},
        ],
        "answer": answer,
    }

dataset = load_dataset("gsm8k", "main", split="train[:500]").map(format_example)

def format_reward(completions, **kwargs):
    pattern = r"^<reasoning>.*?</reasoning>\s*<answer>.*?</answer>$"
    return [0.5 if re.match(pattern, c[0]["content"].strip(), re.S) else 0.0 for c in completions]

def correctness_reward(completions, answer, **kwargs):
    scores = []
    for c, gold in zip(completions, answer):
        m = re.search(r"<answer>(.*?)</answer>", c[0]["content"], re.S)
        pred = m.group(1).strip() if m else ""
        scores.append(2.0 if pred == gold else 0.0)
    return scores

training_args = GRPOConfig(
    output_dir="outputs/qwen25-7b-grpo",
    use_vllm=True,
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=4,
    max_prompt_length=512,
    max_completion_length=512,
    max_steps=100,
    logging_steps=5,
    save_steps=50,
    bf16=True,
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[format_reward, correctness_reward],
    args=training_args,
    train_dataset=dataset,
)

trainer.train()
model.save_lora("outputs/qwen25-7b-grpo-lora")
```

Run training:

```bash
python3 train_grpo.py
```

---

## 4. Quick Troubleshooting

- **OOM during vLLM rollout generation**: Lower `gpu_memory_utilization` in `from_pretrained` (e.g. `0.5`) or reduce `num_generations` from `8` to `4` and `max_completion_length` to `512`.
- **Reward stays flat early on**: Verify your format reward triggers on at least some rollouts; adding a soft partial-format reward helps the policy discover the `<reasoning>` / `<answer>` tags faster.
- **Saving artifacts**: Copy `outputs/qwen25-7b-grpo-lora` to external object storage or your Hugging Face repo before destroying the instance.

---

## Clean Up

When training finishes and your LoRA weights are backed up, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
