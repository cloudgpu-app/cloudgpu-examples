# LLaMA-Factory LoRA Merge, Export & vLLM Serving on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

Once a LLaMA-Factory SFT or DPO LoRA run finishes, merging the adapter into the base checkpoint via `llamafactory-cli export` lets you serve the fine-tuned model directly with vLLM (without per-request LoRA overhead) or quantize it for lower-VRAM deployment.

## 1. VRAM & Host RAM Planning

| Model size | Export & serve step | Typical VRAM + RAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM | BF16 merge + vLLM BF16 serve | 16–24 GB VRAM, 32 GB+ RAM | `export_device: auto` uses GPU when available, CPU fallback otherwise |
| 14B LLM | BF16 merge + vLLM FP8/BF16 serve | 24–48 GB VRAM, 48 GB+ RAM | Keep `export_size: 4` (GB per shard) for clean safetensors shards |
| 32B LLM | BF16 merge + vLLM FP8/AWQ serve | 48–80 GB VRAM, 96 GB+ RAM | Use `export_device: cpu` if GPU VRAM is tighter than host RAM |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Export YAML Config (`merge_lora.yaml`)

Inside your `LLaMA-Factory` directory, create `merge_lora.yaml` pointing to the base model and your trained adapter:

```yaml
### model
model_name_or_path: Qwen/Qwen2.5-7B-Instruct
adapter_name_or_path: saves/qwen25-7b/lora/sft
template: qwen
trust_remote_code: true

### export
export_dir: exports/qwen25-7b-merged
export_size: 4
export_device: auto
export_legacy_format: false
```

Run the merge:

```bash
source .venv/bin/activate
llamafactory-cli export merge_lora.yaml
```

Verify that `exports/qwen25-7b-merged/` contains `config.json`, `tokenizer.json`, and `model-*.safetensors`.

## 3. Smoke-Test with vLLM

Install vLLM in the same or a dedicated virtual environment and launch an OpenAI-compatible server against the merged directory:

```bash
pip install vllm

vllm serve ./exports/qwen25-7b-merged \
  --served-model-name qwen25-7b-custom \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

Send a verification request from a second shell:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen25-7b-custom",
    "messages": [{"role": "user", "content": "Confirm you are ready and reply in one sentence."}],
    "max_tokens": 64
  }'
```

## 4. Optional: Push Merged Model or Download Locally

If you want to persist the merged checkpoint before destroying the instance, either push to your private Hugging Face repo or copy via `scp`:

```bash
huggingface-cli upload <your-org>/qwen25-7b-custom ./exports/qwen25-7b-merged --private
```

## 5. Common Pitfalls

- **Quantized base model in `merge_lora.yaml`**: Never set `quantization_bit: 4` during `llamafactory-cli export`; always merge the LoRA adapter into the full 16-bit (`bf16`/`fp16`) base checkpoint, then quantize afterwards if needed.
- **Missing chat template in vLLM**: Confirm `tokenizer_config.json` inside `exports/qwen25-7b-merged/` includes `chat_template`; otherwise vLLM will reject `/v1/chat/completions` requests unless `--chat-template` is passed.
- **VRAM OOM during GPU merge**: Set `export_device: cpu` in `merge_lora.yaml` if merging a 14B–32B model on a 24 GB GPU with ample system RAM.

## 6. Clean Up

Once your merged model is uploaded or downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
