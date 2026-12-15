# Unsloth Merge & GGUF Quantization Export on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

After fine-tuning a LoRA adapter, exporting it to GGUF lets you run the merged model locally in `llama.cpp`, Ollama, or LM Studio. Running the merge and quantization step on a rented GPU avoids CPU-bound conversion bottlenecks and lets you smoke-test the resulting `.gguf` file before downloading it.

## 1. Memory Planning

| Model size | Merge & GGUF export | Typical VRAM + RAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM | `q4_k_m`, `q8_0`, `f16` | 16–24 GB VRAM, 32 GB+ RAM | `f16` intermediate weights are written before quantization |
| 14B LLM | `q4_k_m`, `q8_0` | 24–48 GB VRAM, 48 GB+ RAM | Keep one quantization target per pass to reduce temporary files |
| 32B LLM | `q4_k_m`, `q5_k_m` | 48–80 GB VRAM, 96 GB+ RAM | High host RAM prevents OOM during `llama-quantize` |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "unsloth[colab-new]" transformers accelerate bitsandbytes
```

Install build tools if `llama.cpp` is not yet compiled on the instance:

```bash
apt-get update && apt-get install -y build-essential cmake git
```

## 3. Merge LoRA and Export GGUF (`export_gguf.py`)

Point `ADAPTER_DIR` to your trained LoRA checkpoint (for example from SFT, DPO, or GRPO):

```python
from unsloth import FastLanguageModel

ADAPTER_DIR = "outputs/final_lora"
OUTPUT_DIR = "exports/my-model-gguf"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=ADAPTER_DIR,
    max_seq_length=4096,
    load_in_4bit=True,
)

# Export multiple quantizations in one run:
# common choices: "q4_k_m" (balanced), "q5_k_m" (higher fidelity), "q8_0" (near-lossless)
model.save_pretrained_gguf(
    OUTPUT_DIR,
    tokenizer,
    quantization_method=["q4_k_m", "q8_0"],
)
```

Run the export:

```bash
source .venv/bin/activate
python3 export_gguf.py
```

Unsloth merges the LoRA into 16-bit weights, invokes `llama.cpp`'s converter and quantizer, and writes the `.gguf` files under `exports/my-model-gguf/`.

## 4. Smoke-Test the Exported GGUF

Verify the quantized model before downloading it by running a quick prompt with `llama-cli` (built by Unsloth inside `llama.cpp/build/bin/`):

```bash
./llama.cpp/build/bin/llama-cli \
  -m exports/my-model-gguf/unsloth.Q4_K_M.gguf \
  -ngl 99 \
  -c 4096 \
  -n 128 \
  -p "Summarize the difference between Q4_K_M and Q8_0 quantization in two sentences."
```

## 5. Optional: Package for Ollama

Create a `Modelfile` alongside the `.gguf`:

```dockerfile
FROM ./unsloth.Q4_K_M.gguf
PARAMETER temperature 0.2
PARAMETER num_ctx 4096
```

Download the `.gguf` and `Modelfile` to your local machine:

```bash
scp -P <SSH_PORT> root@<INSTANCE_IP>:~/exports/my-model-gguf/unsloth.Q4_K_M.gguf ./
```

Then register locally with `ollama create my-finetuned-model -f Modelfile`.

## 6. Common Pitfalls

- **Host RAM OOM during `f16` conversion**: Merging a 14B–32B model into 16-bit before quantizing uses substantial system RAM. Export one quantization method at a time and delete intermediate `f16` files if you do not need them.
- **Chat template mismatch**: Always pass the fine-tuned `tokenizer` to `save_pretrained_gguf` so the GGUF metadata embeds the exact chat template used during training.
- **Slow transfer of large `f16` files**: Download only the quantized `.gguf` (such as `Q4_K_M` or `Q5_K_M`) rather than the full `f16` intermediate file.

## 7. Clean Up

Once your `.gguf` file is downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
