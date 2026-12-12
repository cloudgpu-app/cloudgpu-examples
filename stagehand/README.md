# Use Stagehand with CloudGPU's OpenAI-Compatible API

Connect [Stagehand](https://github.com/browserbase/stagehand) (TypeScript AI browser automation SDK) to [CloudGPU's OpenAI-compatible model API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) for DeepSeek, Kimi, GLM, MiniMax, and more.

## Prerequisites

- Node.js 18+ and Stagehand (`npm install @browserbasehq/stagehand zod`)
- A CloudGPU API key from your [CloudGPU dashboard](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Active model IDs from the [live model catalog](https://cloudgpu.app/v1/models) and current rates on [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## 1. Set Environment Variables

```bash
export CLOUDGPU_API_KEY="YOUR_CLOUDGPU_API_KEY"
export CLOUDGPU_MODEL="deepseek-chat"
```

Replace `deepseek-chat` with any active model ID listed at `https://cloudgpu.app/v1/models`.

## 2. Configure Stagehand with a Custom OpenAI-Compatible Base URL

```ts
import { Stagehand } from "@browserbasehq/stagehand";
import { z } from "zod";

async function main() {
  const stagehand = new Stagehand({
    env: "LOCAL",
    modelName: process.env.CLOUDGPU_MODEL || "deepseek-chat",
    modelClientOptions: {
      apiKey: process.env.CLOUDGPU_API_KEY,
      baseURL: "https://cloudgpu.app/v1",
    },
  });

  await stagehand.init();
  const page = stagehand.page;
  await page.goto("https://cloudgpu.app/gpu-vram-calculator");

  const result = await page.extract({
    instruction: "Extract the page heading and primary description.",
    schema: z.object({
      heading: z.string(),
      description: z.string(),
    }),
  });

  console.log(result);
  await stagehand.close();
}

main().catch(console.error);
```

## Notes

- For agent-driven GPU discovery and on-demand compute via API or MCP, see [Agent API documentation](https://cloudgpu.app/docs/agents?utm_source=github&utm_medium=github&utm_campaign=v4).
- If you self-host a vision-language model on a rented GPU for browser automation, size VRAM first with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) and check [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed).
