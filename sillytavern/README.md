# Using CloudGPU OpenAI-Compatible API with SillyTavern

We're the CloudGPU team. This guide shows how to connect [SillyTavern](https://docs.sillytavern.app/) to CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) using the same prepaid balance as CloudGPU GPU rental.

- Model API overview & live model list: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (if you prefer self-hosting on a rented GPU): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step-by-Step Setup in SillyTavern

1. Open SillyTavern and click the **API Connections** icon (plug icon) in the top bar.
2. Under **API**, select **Chat Completion**.
3. Under **Chat Completion Source**, select **Custom (OpenAI-compatible)**.
4. Fill in the connection fields:
   - **Custom Endpoint (Base URL):** `https://api.cloudgpu.app/v1`
   - **Custom API Key:** Your CloudGPU API key from the CloudGPU dashboard.
   - **Enter a Model ID:** Choose a model listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) (for example, DeepSeek, Kimi, GLM, MiniMax, or Qwen models currently listed on `/api`).
5. Click **Connect**, then click **Test Message** to verify connectivity.

## Recommended Prompt Post-Processing

If you run into role-alternation errors on certain open-weight models, set **Prompt Post-Processing** in SillyTavern to **Merge consecutive messages** or **Semi-strict**.

## Optional: Self-Hosting Your Own Endpoint on a Rented GPU

If you want dedicated throughput or custom GGUF/vLLM/Ollama models, you can size your GPU first with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) and point SillyTavern's Custom OpenAI-compatible endpoint to your rented GPU's vLLM or Ollama server (`per-minute billing`, stops when destroyed; live availability at [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
