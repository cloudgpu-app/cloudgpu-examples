# Fine-Tune LLMs with Axolotl QLoRA on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

**Axolotl** is a YAML-driven fine-tuning harness supporting QLoRA (4-bit NF4), sample packing, FlashAttention-2, and DeepSpeed/FSDP multi-GPU training. This guide walks through running a QLoRA fine-tuning job on a rented GPU and merging the resulting adapter.

---

## 1. GPU & VRAM Requirements

| Base Model | Sequence Length | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B (4-bit QLoRA) | 4096 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B (4-bit QLoRA) | 4096 | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B (4-bit QLoRA) | 4096 | Single 80 GB GPU (H100) or 2× 48 GB GPUs (FSDP) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install packaging ninja wheel
pip install --no-build-isolation "axolotl[flash-attn,deepspeed]"
```

---

## 3. Create a QLoRA Config (`qlora.yaml`)

```yaml
base_model: Qwen/Qwen2.5-7B-Instruct
load_in_4bit: true
adapter: qlora
lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target_linear: true

datasets:
  - path: mlabonne/FineTome-100k
    type: chat_template
    split: train[:2000]

dataset_prepared_path: ./prepared_data
output_dir: ./outputs/qwen25-7b-qlora

sequence_len: 4096
sample_packing: true
pad_to_sequence_len: true

micro_batch_size: 2
gradient_accumulation_steps: 4
num_epochs: 1
optimizer: paged_adamw_8bit
lr_scheduler: cosine
learning_rate: 0.0002

bf16: auto
tf32: true
gradient_checkpointing: true
flash_attention: true
logging_steps: 10
saves_per_epoch: 1
```

---

## 4. Preprocess, Train, and Merge

Preprocess the dataset once (tokenization + sample packing):

```bash
axolotl preprocess qlora.yaml
```

Launch training:

```bash
axolotl train qlora.yaml
```

Merge the trained LoRA adapter back into 16-bit weights for vLLM / SGLang serving:

```bash
axolotl merge-lora qlora.yaml --lora-model-dir ./outputs/qwen25-7b-qlora
```

---

## 5. Quick Troubleshooting

- **OOM on a 24 GB GPU**: Set `micro_batch_size: 1`, increase `gradient_accumulation_steps: 8`, or reduce `sequence_len` from `4096` to `2048`.
- **FlashAttention-2 build errors**: Ensure CUDA toolkit headers match your PyTorch CUDA version, or set `flash_attention: false` and `sdp_attention: true` to use PyTorch SDPA.
- **Artifact persistence**: Upload `./outputs/qwen25-7b-qlora` (or the merged checkpoint) to Hugging Face or external object storage before destroying the instance.

---

## Clean Up

When training finishes and your checkpoints are backed up, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
