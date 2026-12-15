# SGLang Offline Batch Inference on a Rented Cloud GPU

Run high-throughput offline batch inference with SGLang's `Engine` API on a single rented GPU—without spinning up an HTTP server—for bulk classification, extraction, synthetic dataset generation, or document summarization.

*We're the CloudGPU team. This guide works on any Linux GPU host with CUDA and Python 3.10+.*

---

## 1. Pick the Right GPU Before Renting

Offline batching maximizes GPU utilization because SGLang schedules continuous batches with RadixAttention prefix caching directly in-process. Before renting, check total VRAM (model weights + KV cache for your target batch concurrency + runtime overhead) with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator).

- **7B–14B models (FP16 / BF16 or 4-bit quantized):** 24 GB–48 GB VRAM
- **32B–72B models (quantized or multi-GPU tensor parallel):** 48 GB–80 GB+ VRAM

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Install SGLang

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "sglang[all]"
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Run Offline Batch Inference

Create `batch_infer.py` to process a JSONL file of prompts in chunks and write outputs incrementally so progress is preserved if you adjust batch sizes:

```python
import json
from pathlib import Path
import sglang as sgl

MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"  # replace with your target model ID
INPUT_FILE = Path("prompts.jsonl")
OUTPUT_FILE = Path("outputs.jsonl")
CHUNK_SIZE = 128

sampling_params = {
    "temperature": 0.2,
    "top_p": 0.9,
    "max_new_tokens": 256,
}


def main():
    llm = sgl.Engine(
        model_path=MODEL_PATH,
        tp_size=1,
        mem_fraction_static=0.85,
    )

    prompts = [
        json.loads(line)["prompt"]
        for line in INPUT_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    with OUTPUT_FILE.open("w", encoding="utf-8") as out:
        for i in range(0, len(prompts), CHUNK_SIZE):
            batch = prompts[i : i + CHUNK_SIZE]
            results = llm.generate(batch, sampling_params)
            for prompt, res in zip(batch, results):
                out.write(
                    json.dumps(
                        {"prompt": prompt, "text": res["text"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    llm.shutdown()


if __name__ == "__main__":
    main()
```

Run it:

```bash
python3 batch_infer.py
```

---

## 4. Practical Tuning Tips

- **Shared system prompts:** Keep a consistent system prefix across prompts so RadixAttention reuses the cached KV prefix automatically.
- **Avoid OOM on long outputs:** If `max_new_tokens` is large, lower `mem_fraction_static` from `0.85` to `0.78` or reduce `CHUNK_SIZE`.
- **Multi-GPU scaling:** Set `tp_size=2` (or `4`) when running larger checkpoints across multiple GPUs on the same host.
- **Clean teardown:** Download `outputs.jsonl` and destroy the GPU instance when the batch finishes so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
