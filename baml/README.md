# Using CloudGPU with BAML

We're the CloudGPU team. This guide explains how to configure [BAML](https://github.com/BoundaryML/baml) (typed prompt & structured-output DSL for Python, TypeScript, Ruby, and Go) to call CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API with BAML

Install BAML and initialize `baml_src/`:

```sh
pip install baml-py
baml-cli init
```

Export your CloudGPU API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Define a client in `baml_src/clients.baml` using the `openai-generic` provider (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```baml
client<llm> CloudGPU {
  provider openai-generic
  options {
    base_url "https://api.cloudgpu.app/v1"
    api_key env.CLOUDGPU_API_KEY
    model "<model-id>"
  }
}
```

Use the client in a typed BAML function (`baml_src/extract.baml`):

```baml
class GpuRequirement {
  model_name string
  quantization string
  min_vram_gb int
}

function ExtractGpuRequirement(note: string) -> GpuRequirement {
  client CloudGPU
  prompt #"
    Extract the model name, quantization, and minimum VRAM in GB from this note:
    {{ note }}

    {{ ctx.output_format }}
  "#
}
```

Generate the typed client and call it from Python:

```sh
baml-cli generate
```

```python
from baml_client import b

req = b.ExtractGpuRequirement("Running Qwen3-32B at INT4 with 8K context needs around 20 GB VRAM.")
print(req)
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For dedicated throughput, private workloads, or custom fine-tuned weights:

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point your `openai-generic` client in `baml_src/clients.baml` at your rented instance:
   - **vLLM:** `base_url "http://<your-instance-host>:<port>/v1"`, `api_key "EMPTY"`
   - **Ollama (OpenAI-compatible):** `base_url "http://<your-instance-host>:<port>/v1"`, `api_key "ollama"`
4. Destroy the GPU instance when your job or environment is no longer needed so billing stops immediately.

## Troubleshooting

- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in your shell or `.env` file and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
- **Schema parsing retries:** Keep `{{ ctx.output_format }}` in your BAML prompt so the model receives the exact target JSON schema.
