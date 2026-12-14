# Ollama Custom `Modelfile` & GGUF Import on a Rented GPU

We're the CloudGPU team. This guide shows how to package a local GGUF checkpoint (and optional LoRA adapter) with an Ollama `Modelfile` on a rented GPU instance so you can serve it through Ollama's OpenAI-compatible API.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Create a `Modelfile` pointing to your GGUF

Save a `Modelfile` next to your downloaded `.gguf` file:

```dockerfile
FROM ./my-model-Q4_K_M.gguf

# Optional: attach a GGUF LoRA adapter
# ADAPTER ./my-lora-f16.gguf

PARAMETER num_ctx 16384
PARAMETER temperature 0.2
PARAMETER num_gpu 99

SYSTEM """
You are a concise technical assistant. Answer directly with working commands.
"""
```

> Match `num_ctx` to your available GPU VRAM. You can estimate VRAM requirements before choosing a GPU with [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Build and register the model in Ollama

```bash
ollama create my-custom-model -f Modelfile
ollama list
```

## 3. Verify GPU offload and test via OpenAI-compatible API

```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-custom-model",
    "messages": [
      {"role": "user", "content": "Show a curl command to check if Ollama is running."}
    ],
    "max_tokens": 128
  }'
```

Confirm `100% GPU` offload with:

```bash
ollama ps
```

## 4. Tip on chat templates

If your GGUF metadata already includes `tokenizer.chat_template`, Ollama automatically picks it up. Only override `TEMPLATE` in `Modelfile` if the model outputs malformed stop tokens or ignores system prompts.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
