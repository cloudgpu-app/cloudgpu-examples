# LLM Compressor FP8 & W4A16 Quantization for vLLM on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

`llm-compressor` (the official vLLM quantization toolkit) compresses BF16/FP16 checkpoints into `FP8_DYNAMIC` or calibrated `W4A16` (AWQ / GPTQ-style) `compressed-tensors` formats that vLLM loads natively without runtime re-quantization.

## 1. VRAM Planning

| Model size | Quantization target | Typical VRAM + RAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM | `FP8_DYNAMIC` or `W4A16` (256–512 calib samples) | 24 GB VRAM, 32 GB+ RAM | `FP8_DYNAMIC` needs no calibration dataset and finishes quickly |
| 14B LLM | `FP8_DYNAMIC` or `W4A16` | 48 GB VRAM, 48 GB+ RAM | Calibration pass runs layer-by-layer to bound peak VRAM |
| 32B–70B LLM | `FP8_DYNAMIC` or `W4A16` | 80 GB VRAM, 96 GB+ RAM | Use `device_map="auto"` across 1x–2x 80 GB GPUs |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install llmcompressor transformers accelerate datasets vllm
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Quantize to FP8 (`quantize_fp8.py`)

`FP8_DYNAMIC` quantizes linear weights to FP8 and computes activation scales dynamically at inference time (ideal for Ada/Hopper GPUs):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SAVE_DIR = "./outputs/qwen25-7b-fp8"

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", torch_dtype="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_DYNAMIC",
    ignore=["lm_head"],
)

oneshot(model=model, recipe=recipe)

model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
print("Saved FP8 checkpoint to", SAVE_DIR)
```

Run it:

```bash
source .venv/bin/activate
python3 quantize_fp8.py
```

> For `W4A16` (4-bit weights, 16-bit activations for 24 GB consumer GPUs), swap `QuantizationModifier` for `AWQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])` and pass `dataset="open_platypus"` (or your own calibration JSONL) with `num_calibration_samples=256` and `max_seq_length=2048` to `oneshot(...)`.

## 4. Smoke-Test the Compressed Model in vLLM

```bash
vllm serve ./outputs/qwen25-7b-fp8 \
  --served-model-name qwen25-7b-fp8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

Verify with `curl` from a second terminal:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen25-7b-fp8",
    "messages": [{"role": "user", "content": "Explain FP8_DYNAMIC vs W4A16 in two sentences."}],
    "max_tokens": 96
  }'
```

## 5. Common Pitfalls

- **Missing `ignore=["lm_head"]`**: Quantizing `lm_head` often degrades output quality noticeably; always keep `lm_head` in `ignore`.
- **Hardware support for FP8**: Native FP8 tensor-core acceleration requires Ada Lovelace (compute capability 8.9) or Hopper (9.0+) GPUs. On Ampere (8.0/8.6) GPUs, use `W4A16` (Marlin kernel) instead.
- **Forgetting `save_compressed=True`**: Passing `save_compressed=True` writes packed `compressed-tensors` weights so vLLM loads them at reduced VRAM immediately.

## 6. Clean Up

Once your quantized checkpoint is uploaded or downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
