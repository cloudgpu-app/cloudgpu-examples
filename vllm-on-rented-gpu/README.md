# Run vLLM on a Rented CloudGPU Instance

We're the CloudGPU team. This guide runs an OpenAI-compatible [vLLM](https://docs.vllm.ai/) endpoint on a [rented GPU](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=github&utm_medium=github&utm_campaign=v4) and connects a local client over SSH.

## 1. Size VRAM Before Renting

Check weight memory, KV cache, and concurrency headroom before picking a GPU tier using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 open-weight models, no signup) or the local [`vram-preflight-cli`](../vram-preflight-cli/).

## 2. Launch a GPU Instance

1. Pick an available GPU tier and container image on the [CloudGPU Deploy page](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Review live rates and billing rules on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
3. Connect to your instance via SSH once it is running.

## 3. Install and Start vLLM

```bash
pip install -U vllm
```

Launch an OpenAI-compatible server (example using Qwen2.5-7B-Instruct on a single GPU):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype auto \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
```

### Common Sizing Flags

- **Tighter VRAM / higher concurrency**: add `--kv-cache-dtype fp8` on GPUs that support FP8 KV cache, or lower `--max-model-len` and `--max-num-seqs`.
- **Multi-GPU tensor parallelism**: add `--tensor-parallel-size 2` (or `4` / `8` to match your rented GPU count).
- **Tool calling / structured outputs**: enable `--enable-auto-tool-choice --tool-call-parser hermes` (use the parser matching your model).

## 4. Connect a Local Client Over SSH

Keep the vLLM process running on the GPU host. In a new terminal on your local machine, use the same SSH destination you used to connect to the instance. Replace `USER@HOST` and add the SSH port option (`-p PORT`) if your instance uses a custom port.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18000:127.0.0.1:8000 USER@HOST
```

In a second local terminal, check that the server lists your model:

```bash
curl --fail --silent --show-error http://127.0.0.1:18000/v1/models
```

If SSH reports that the local port is already in use, change `18000` in the tunnel and both client examples. Keep the remote port at `8000` unless you changed the vLLM launch command. A successful SSH connection still requires the vLLM process to be running on the GPU host.

### Call the Endpoint from an OpenAI SDK

`EMPTY` below is a client placeholder. This example relies on the SSH tunnel and loopback listeners for access. Keep that setup for individual testing. For a shared service, use authenticated HTTPS before exposing the endpoint.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18000/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Explain PagedAttention in two sentences."}],
)
print(resp.choices[0].message.content)
```

If a basic completion succeeds but scoring long prompts with `prompt_logprobs` runs out of memory, follow the [prompt logprobs memory runbook](prompt-logprobs-memory.md).

## 5. Clean Up When Done

Destroy the instance from the CloudGPU console or API when your batch or serving session finishes — billing stops when the instance is destroyed. See [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) for current billing details.
