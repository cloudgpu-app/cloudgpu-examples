# TRL GRPO Reasoning Fine-Tuning with vLLM Rollouts on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any Linux GPU instance with CUDA and PyTorch.

Group Relative Policy Optimization (GRPO) in `trl` trains reasoning models using programmatic reward functions (such as exact-match math verification, unit tests, or JSON schema checks) without a separate critic network. Pairing `GRPOTrainer` with `use_vllm=True` speeds up generation rollouts dramatically.

## 1. VRAM Planning

| Model size & rollout setup | Precision & LoRA | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 1.5B–3B LLM (`num_generations=4`) | BF16 LoRA + colocated vLLM | 16–24 GB | Set `vllm_gpu_memory_utilization=0.35` so vLLM and trainer share one GPU |
| 7B LLM (`num_generations=4–8`) | BF16 LoRA + colocated vLLM | 48–80 GB | Use `gradient_checkpointing=True` and cap `max_completion_length=1024` |
| 7B–14B LLM (2x GPU server mode) | 1 GPU for `trl vllm-serve` + 1 GPU for `GRPOTrainer` | 2x 48–80 GB | Eliminates memory contention between rollout and backward passes |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "trl[vllm]" peft datasets accelerate bitsandbytes
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. GRPO Training Script (`train_grpo.py`)

This example uses a deterministic format + exact-answer reward function on a math-style JSONL dataset (`tasks.jsonl` with `prompt` and `answer` fields):

```python
import re
from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

def format_reward(completions, **kwargs):
    pattern = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL)
    return [0.5 if pattern.search(c) else 0.0 for c in completions]

def accuracy_reward(completions, answer, **kwargs):
    scores = []
    for c, gold in zip(completions, answer):
        m = re.search(r"<answer>(.*?)</answer>", c, re.DOTALL)
        pred = m.group(1).strip() if m else ""
        scores.append(1.0 if pred == str(gold).strip() else 0.0)
    return scores

dataset = load_dataset("json", data_files="tasks.jsonl", split="train")

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

args = GRPOConfig(
    output_dir="outputs/trl-grpo-3b",
    learning_rate=5e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    num_generations=4,
    max_prompt_length=512,
    max_completion_length=1024,
    num_train_epochs=1,
    bf16=True,
    gradient_checkpointing=True,
    use_vllm=True,
    vllm_mode="colocate",
    vllm_gpu_memory_utilization=0.35,
    logging_steps=5,
    save_steps=100,
    report_to="none",
)

trainer = GRPOTrainer(
    model=MODEL_NAME,
    reward_funcs=[format_reward, accuracy_reward],
    args=args,
    train_dataset=dataset,
    peft_config=peft_config,
)

trainer.train()
trainer.save_model("outputs/trl-grpo-3b/final_lora")
```

## 4. Run in `tmux` and Monitor

```bash
tmux new -s trl-grpo
source .venv/bin/activate
python3 train_grpo.py
```

Watch GPU memory and utilization in a second terminal:

```bash
watch -n 2 nvidia-smi
```

## 5. Download the Trained LoRA

Copy the saved adapter off the instance before destroying it:

```bash
scp -r -P <SSH_PORT> root@<INSTANCE_IP>:~/outputs/trl-grpo-3b/final_lora ./grpo_lora
```

## 6. Common Pitfalls

- **OOM with `vllm_mode="colocate"`**: Lower `vllm_gpu_memory_utilization` to `0.25–0.35`, reduce `num_generations` to `4`, or switch to 2-GPU `vllm_mode="server"` (`trl vllm-serve --model ...`).
- **Zero reward variance (`std == 0`)**: If all `num_generations` completions score `0.0` on hard prompts, GRPO advantages vanish. Mix easier warm-up tasks and partial-credit format rewards into the dataset.
- **Reward hacking on length**: Cap `max_completion_length` and inspect sampled rollouts every 50–100 steps.

## 7. Clean Up

Once your LoRA adapter is downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
