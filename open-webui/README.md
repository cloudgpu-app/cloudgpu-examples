# Using CloudGPU OpenAI-Compatible API with Open WebUI

We're the CloudGPU team. This guide explains how to connect [Open WebUI](https://docs.openwebui.com/) to CloudGPU's OpenAI-compatible model API (`https://cloudgpu.app/v1`), or to a self-hosted vLLM/Ollama server running on a rented GPU.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Connect via CloudGPU Model API (OpenAI-Compatible)

### Via Open WebUI Admin Panel

1. Sign in to Open WebUI as an administrator and open **Admin Panel -> Settings -> Connections**.
2. Under **OpenAI API**, click **+** to add a new connection:
   - **URL:** `https://cloudgpu.app/v1`
   - **API Key:** Your CloudGPU API key from the CloudGPU dashboard.
3. Click the **Verify Connection** icon (refresh/check button) to confirm Open WebUI can fetch `/v1/models`.
4. Click **Save**. Use the model IDs shown by the verified connection.

### Via Docker Environment Variables

For a fresh local Docker setup, prepare `OPENAI_API_KEY` securely as an exported shell variable before running the command. You can also omit `-e OPENAI_API_KEY` and enter the key in the admin panel.

```bash
docker run -d \
  -p 127.0.0.1:3000:8080 \
  -e OPENAI_API_BASE_URL="https://cloudgpu.app/v1" \
  -e OPENAI_API_KEY \
  -v open-webui:/app/backend/data \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```

Open `http://127.0.0.1:3000` on the Docker host.

## Option 2: Connect Open WebUI to Self-Hosted vLLM or Ollama on a Rented GPU

If you need dedicated GPU throughput or custom weights:

1. Check how much VRAM your model, quantization, and context length require with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. In Open WebUI **Admin Panel -> Settings -> Connections**:
   - For **vLLM**: add an **OpenAI API** connection pointing to `http://<your-instance-host>:<port>/v1` with your vLLM API key.
   - For **Ollama**: add an **Ollama API** connection pointing to `http://<your-instance-host>:11434`.

## Troubleshooting

Check the model catalogue directly from the Open WebUI host, or from inside the container if it has `curl`:

```bash
curl --fail --silent --show-error https://cloudgpu.app/v1/models
```

A model-list response checks reachability and the base URL. Use the admin panel's connection check to verify the saved connection and key.

- **Unexpected redirect or 401:** Set the base URL directly to `https://cloudgpu.app/v1`. The older `api.cloudgpu.app` hostname redirects to a different host, and HTTP clients can drop the authorization header on a cross-host redirect. If the direct connection returns 401 or 403, check the saved key and the gateway's response.
- **Docker restart still uses the old URL:** Open WebUI persists connection settings in its data volume. Update the existing CloudGPU connection in **Admin Panel → Settings → Connections** and save it. Keep the volume so you retain your chats and settings.
- **Long responses time out:** Check whether the request reached the upstream server and whether a reverse proxy has its own timeout. Adjust `AIOHTTP_CLIENT_TIMEOUT` only if Open WebUI's outbound request timeout is the one being hit.
