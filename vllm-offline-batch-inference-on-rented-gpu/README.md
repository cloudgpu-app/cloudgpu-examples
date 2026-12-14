# Run High-Throughput Offline Batch Inference with vLLM on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

For bulk dataset labeling, document summarization, or synthetic data generation, vLLM's Python `LLM` offline API bypasses HTTP overhead and saturates GPU compute across large prompt batches. This guide shows how to process a JSONL dataset in chunks on a rented GPU and save results incrementally.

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
pip install "vllm>=0.6.4"
```

---

## 3. Batch Processing Script (`batch_infer.py`)

Create an input file `input.jsonl` where each line is `{"id": "1", "text": "..."}`, then run:

```python
import json
from pathlib import Path
from vllm import LLM, SamplingParams

MODEL = "Qwen/Qwen2.5-7B-Instruct"
INPUT_PATH = Path("input.jsonl")
OUTPUT_PATH = Path("output.jsonl")
CHUNK_SIZE = 256

llm = LLM(
    model=MODEL,
    max_model_len=8192,
    gpu_memory_utilization=0.90,
    enable_prefix_caching=True,
)
tokenizer = llm.get_tokenizer()
sampling = SamplingParams(temperature=0.2, max_tokens=256)

def build_prompt(text: str) -> str:
    messages = [
        {"role": "system", "content": "Summarize the following text in two concise sentences."},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

rows = [json.loads(line) for line in INPUT_PATH.read_text().splitlines() if line.strip()]

with OUTPUT_PATH.open("w") as out:
    for i in range(0, len(rows), CHUNK_SIZE):
        batch = rows[i : i + CHUNK_SIZE]
        prompts = [build_prompt(r["text"]) for r in batch]
        outputs = llm.generate(prompts, sampling)
        for row, res in zip(batch, outputs):
            out.write(json.dumps({
                "id": row["id"],
                "summary": res.outputs[0].text.strip(),
            }, ensure_ascii=False) + "\n")
        out.flush()
        print(f"Processed {min(i + CHUNK_SIZE, len(rows))}/{len(rows)}")
```

Run the batch job:

```bash
python3 batch_infer.py
```

---

## 4. Quick Troubleshooting

- **OOM on long documents**: Lower `max_model_len` (e.g. `4096`) or set `gpu_memory_utilization=0.85` and `max_num_seqs=64`.
- **Resuming interrupted jobs**: Skip IDs already present in `output.jsonl` before building `rows`, and sync `output.jsonl` to external object storage periodically.

---

## Clean Up

When your batch job finishes and `output.jsonl` is downloaded or uploaded to object storage, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
