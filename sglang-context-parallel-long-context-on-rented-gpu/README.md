# SGLang Context Parallel for Long-Context Serving on Rented GPUs

Shard long-context attention and KV cache across multiple rented GPUs with [SGLang](https://github.com/sgl-project/sglang) Context Parallelism when single-GPU VRAM cannot hold 64k–128k+ token prompts.

> Maintained by the CloudGPU team. Estimate multi-GPU VRAM and KV cache requirements before renting with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

## Prerequisites

- A rented multi-GPU Linux instance (2× or 4× GPUs with NVLink or high-bandwidth PCIe, e.g. 2× A100 80GB or 2× H100 80GB).
- `sglang` installed (`pip install "sglang[all]"`).

## 1. Launch SGLang with Context Parallelism

Combine tensor parallelism (`--tp`) and context parallelism (`--context-parallel-size` / `--decode-context-parallel-size`) based on your model architecture and attention backend:

```bash
python3 -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \
  --tp 2 \
  --context-length 65536 \
  --attention-backend flashinfer \
  --mem-fraction-static 0.88 \
  --host 0.0.0.0 \
  --port 30000
```

For decode context parallelism on supported architectures (e.g. MLA / non-SWA backends):

```bash
python3 -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3 \
  --tp 8 \
  --decode-context-parallel-size 2 \
  --attention-backend flashinfer \
  --host 0.0.0.0 \
  --port 30000
```

## 2. Verify Long-Context Inference

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:30000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    messages=[{"role": "user", "content": "List three bottlenecks in 64k-token prefill."}],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

## Troubleshooting

- **Sliding-window attention (SWA) + Triton backend**: If you hit SWA sub-pool assertion errors when enabling `--decode-context-parallel-size > 1` with the Triton backend, switch `--attention-backend` (e.g. `flashinfer` / `fa3`) or fall back to `--decode-context-parallel-size 1`.
- **NCCL hangs on multi-GPU instances**: Set `NCCL_DEBUG=INFO` and verify `nvidia-smi topo -m` to confirm peer-to-peer links before scaling context length.
