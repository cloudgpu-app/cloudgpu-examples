# Evaluate LLMs with lm-evaluation-harness (vLLM Backend) on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

EleutherAI's **lm-evaluation-harness** (`lm_eval`) is the standard open framework for evaluating LLMs on benchmarks like GSM8K, MMLU, ARC, and HellaSwag. Running it with the **vLLM backend** on a rented GPU completes full benchmark suites far faster than naive PyTorch evaluation loops.

---

## 1. GPU & VRAM Requirements

| Model Size | Precision | Suggested GPU |
| :--- | :---: | :--- |
| 7B – 8B | BF16 / FP8 | Single 24 GB GPU (e.g., RTX 4090) |
| 14B – 32B | FP8 / AWQ | Single 48 GB (L40S) or 80 GB (H100) GPU |
| 70B | FP8 | Single 80 GB GPU (H100) or 2× 48 GB GPUs (`tensor_parallel_size=2`) |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "lm-eval[vllm]"
```

---

## 3. Run Benchmarks with the vLLM Backend

Evaluate a 7B model on `gsm8k` and `hellaswag` with automatic batching:

```bash
lm_eval --model vllm \
  --model_args pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=auto,gpu_memory_utilization=0.90,max_model_len=4096 \
  --tasks gsm8k,hellaswag \
  --batch_size auto \
  --output_path ./eval_results/qwen25-7b
```

For a 70B FP8 model across 2 GPUs:

```bash
lm_eval --model vllm \
  --model_args pretrained=neuralmagic/Meta-Llama-3.1-70B-Instruct-FP8,tensor_parallel_size=2,gpu_memory_utilization=0.90 \
  --tasks mmlu,gsm8k \
  --batch_size auto \
  --output_path ./eval_results/llama31-70b-fp8
```

To evaluate a local LoRA adapter or merged fine-tuned checkpoint, point `pretrained=` to your local directory (e.g., `pretrained=./exports/qwen25-7b-merged`).

---

## 4. Quick Troubleshooting

- **Quick smoke test before a full run**: Pass `--limit 50` to verify formatting and chat template handling in seconds before running the full dataset.
- **Chat-tuned models**: Add `--apply_chat_template` when evaluating instruct models on generative benchmarks like `gsm8k`.
- **Save results**: Copy `./eval_results/` off the instance before destroying it.

---

## Clean Up

When evaluation finishes and your JSON scorecards are saved, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
