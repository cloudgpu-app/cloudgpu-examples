# SGLang Dynamic LoRA Hot-Swap on a Rented Cloud GPU

Serve a shared base model with multiple LoRA adapters in SGLang and dynamically load or unload adapters at runtime—without restarting the server—so multi-tenant workloads share one rented GPU efficiently.

*We're the CloudGPU team. This guide works on any Linux GPU host running SGLang with Python 3.10+.*

---

## 1. Size Your GPU Before Renting

Serving multiple LoRA adapters adds adapter weights and a LoRA memory pool on top of the base model weights and KV cache. Before renting a GPU, check baseline weight + KV cache requirements with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator) and leave extra VRAM headroom for your `--max-loras-per-batch`.

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Launch SGLang with LoRA Support

```bash
pip install "sglang[all]" openai
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 30000 \
  --enable-lora \
  --max-loras-per-batch 4 \
  --max-lora-rank 64 \
  --lora-backend triton \
  --mem-fraction-static 0.82
```

---

## 3. Dynamically Load, Query, and Unload Adapters

Load a new LoRA adapter at runtime via SGLang's management endpoint:

```bash
curl -s http://127.0.0.1:30000/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{
    "lora_name": "support-v1",
    "lora_path": "/path/to/support-lora-adapter"
  }'
```

Send an OpenAI-compatible request targeting that adapter via `extra_body` (or `lora_path`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Draft a concise incident update."}],
    extra_body={"lora_path": "support-v1"},
    max_tokens=128,
)
print(resp.choices[0].message.content)
```

Unload the adapter when it is no longer needed:

```bash
curl -s http://127.0.0.1:30000/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "support-v1"}'
```

---

## 4. Practical Tips

- **Set `--max-lora-rank` tightly:** Match it to the highest rank (`r`) among your adapters so SGLang doesn't over-allocate LoRA buffers.
- **Leave KV headroom:** Keep `--mem-fraction-static` around `0.80–0.85` when swapping adapters under concurrent load.
- **Teardown after runs:** Destroy the GPU instance when finished so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
