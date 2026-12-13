# Running ExLlamaV2 on a Rented Cloud GPU

Run **ExLlamaV2** for fast EXL2-quantized LLM inference on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

> ExLlamaV2 is a standalone inference library for EXL2 and GPTQ weights with paged/dynamic batching and quantized KV cache (FP8 / Q4 / Q6 / Q8). If you prefer an OpenAI-compatible HTTP server built on top of ExLlamaV2, see [`../tabbyapi/`](../tabbyapi/).

## 1. Pick a GPU by EXL2 Quantization Size

Use this quick VRAM rule of thumb for EXL2 models:

```
VRAM ≈ (params_B × bpw / 8) + KV_cache + ~1.5 GB CUDA/overhead
```

| Model Size | EXL2 Bitrate | Approx. Weights | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| 8B | 6.0 bpw | ~6.0 GB | 16 GB+ |
| 14B | 4.5–5.0 bpw | ~8–9 GB | 16–24 GB |
| 32B | 4.0–4.5 bpw | ~16–18 GB | 24 GB (single) |
| 70B | 4.0 bpw | ~35 GB | 48 GB (single) or 2× 24 GB |
| 70B | 6.0 bpw | ~52 GB | 80 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install ExLlamaV2

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/exl2-env
source ~/exl2-env/bin/activate
pip install --upgrade pip
pip install exllamav2 huggingface_hub
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Download an EXL2 Model

Pull a pre-quantized EXL2 checkpoint (replace the repo and revision with your target model):

```bash
huggingface-cli download turboderp/Llama-3.1-8B-Instruct-exl2 \
  --revision 6.0bpw \
  --local-dir ~/models/llama-3.1-8b-6.0bpw
```

## 4. Run Dynamic-Batched Inference in Python

Save the following as `run_exl2.py`:

```python
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache_Q4, ExLlamaV2Tokenizer
from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2Sampler

model_dir = "/root/models/llama-3.1-8b-6.0bpw"

config = ExLlamaV2Config(model_dir)
config.max_seq_len = 8192
config.arch_compat_overrides()

model = ExLlamaV2(config)
cache = ExLlamaV2Cache_Q4(model, max_seq_len=8192, lazy=True)
model.load_autosplit(cache, progress=True)

tokenizer = ExLlamaV2Tokenizer(config)
generator = ExLlamaV2DynamicGenerator(model=model, cache=cache, tokenizer=tokenizer)

settings = ExLlamaV2Sampler.Settings(temperature=0.6, top_p=0.9)
output = generator.generate(
    prompt="Explain how EXL2 mixed-bitrate quantization works in 3 bullet points:\n",
    max_new_tokens=200,
    gen_settings=settings,
)
print(output)
```

Run it:

```bash
python3 run_exl2.py
```

### Multi-GPU Split

`model.load_autosplit(cache)` automatically distributes layers across all visible GPUs. To restrict to specific GPUs, set `CUDA_VISIBLE_DEVICES=0,1`.

### Quantized KV Cache Options

Swap `ExLlamaV2Cache_Q4` for:
- `ExLlamaV2Cache` (FP16 — full precision KV cache)
- `ExLlamaV2Cache_FP8` (FP8 — ~50% KV memory reduction)
- `ExLlamaV2Cache_Q6` / `ExLlamaV2Cache_Q4` (higher compression for long context windows)

## 5. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your run finishes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
