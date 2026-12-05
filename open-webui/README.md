# Using CloudGPU OpenAI-Compatible API with Open WebUI

We're the CloudGPU team. This guide explains how to connect [Open WebUI](https://docs.openwebui.com/) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`), or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect via CloudGPU Model API (OpenAI-Compatible)

### Via Open WebUI Admin Panel

1. Sign in to Open WebUI as an administrator and open **Admin Panel -> Settings -> Connections**.
2. Under **OpenAI API**, click **+** to add a new connection:
   - **URL:** `https://api.cloudgpu.app/v1`
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
3. Click the **Verify Connection** icon (refresh/check button) to confirm Open WebUI can fetch `/v1/models`.
4. Click **Save**. Available models listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (such as DeepSeek, Kimi, GLM, MiniMax, and Qwen models currently on `/api`) will appear in the model selector.

### Via Docker Environment Variables

If you run Open WebUI in Docker and want to preconfigure the connection at container startup:

```bash
docker run -d \
  -p 3000:8080 \
  -e OPENAI_API_BASE_URL="https://api.cloudgpu.app/v1" \
  -e OPENAI_API_KEY="YOUR_CLOUDGPU_API_KEY" \
  -v open-webui:/app/backend/data \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

## Option 2: Connect Open WebUI to Self-Hosted vLLM or Ollama on a Rented GPU

If you need dedicated GPU throughput or custom weights:

1. Check how much VRAM your model, quantization, and context length require with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Open WebUI **Admin Panel -> Settings -> Connections**:
   - For **vLLM**: add an **OpenAI API** connection pointing to `http://<your-instance-host>:<port>/v1` with your vLLM API key.
   - For **Ollama**: add an **Ollama API** connection pointing to `http://<your-instance-host>:11434`.

## Troubleshooting

- **Model list is empty:** Confirm the URL ends with `/v1` (not `/v1/chat/completions`) and that your API key is active.
- **401 / 403 errors:** Verify your CloudGPU API key has no leading/trailing spaces and your account has prepaid balance.
- **Timeouts on long reasoning responses:** Increase Open WebUI's request timeout (`AIOHTTP_CLIENT_TIMEOUT`) if running long-context reasoning models.
