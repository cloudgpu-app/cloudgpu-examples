# Fine-Tune LLMs with LLaMA-Factory on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**LLaMA-Factory** provides a unified CLI and WebUI (`LLaMA Board`) for SFT, LoRA, QLoRA, DPO, and ORPO fine-tuning across 100+ LLMs and VLMs (Qwen, Llama, DeepSeek, Mistral, and more). This guide covers running a 4-bit QLoRA fine-tuning job on a rented GPU and exporting merged weights.

---

## 1. GPU & VRAM Requirements

| Base Model | Mode | Suggested GPU |
| :--- | :--- | :--- |
| 7B – 8B | 4-bit QLoRA (`cutoff_len: 2048–4096`) | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | 4-bit QLoRA | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | 4-bit QLoRA + DeepSpeed ZeRO-3 | 2× 48 GB or 2× 80 GB GPUs |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[torch,metrics,bitsandbytes]"
```

Verify the CLI:

```bash
llamafactory-cli version
```

---

## 3. Create a QLoRA Training Config (`qwen25_qlora.yaml`)

```yaml
model_name_or_path: Qwen/Qwen2.5-7B-Instruct
quantization_bit: 4
quantization_method: bitsandbytes

stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all

dataset: identity,alpaca_en_demo
template: qwen
cutoff_len: 2048
max_samples: 2000
overwrite_cache: true
preprocessing_num_workers: 4

output_dir: saves/qwen25-7b/lora/sft
logging_steps: 10
save_steps: 200
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
```

---

## 4. Train, Chat, and Export

Run training:

```bash
llamafactory-cli train qwen25_qlora.yaml
```

Test the trained adapter interactively in the terminal:

```bash
llamafactory-cli chat \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --adapter_name_or_path saves/qwen25-7b/lora/sft \
  --template qwen
```

Or launch the browser-based WebUI (forward port `7860` over SSH):

```bash
GRADIO_SERVER_NAME=0.0.0.0 llamafactory-cli webui
```

Merge the LoRA adapter into a standalone 16-bit checkpoint for vLLM / SGLang serving:

```bash
llamafactory-cli export \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --adapter_name_or_path saves/qwen25-7b/lora/sft \
  --template qwen \
  --finetuning_type lora \
  --export_dir exports/qwen25-7b-merged \
  --export_size 4
```

---

## 5. Quick Troubleshooting

- **OOM on a 24 GB GPU**: Reduce `per_device_train_batch_size` to `1`, increase `gradient_accumulation_steps` to `8`, or lower `cutoff_len` to `1024`.
- **Backing up weights**: Push `saves/qwen25-7b/lora/sft` or `exports/qwen25-7b-merged` to Hugging Face or external object storage before destroying the instance.

---

## Clean Up

When training and export finish, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
