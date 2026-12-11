# Using CloudGPU with LangChain4j

We're the CloudGPU team. This guide explains how to configure [LangChain4j](https://github.com/langchain4j/langchain4j) (Java LLM & AI Agent framework) to call CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API with LangChain4j

Add the `langchain4j-open-ai` dependency to your `pom.xml` (or `build.gradle`):

```xml
<dependency>
    <groupId>dev.langchain4j</groupId>
    <artifactId>langchain4j-open-ai</artifactId>
    <version>1.0.0</version>
</dependency>
```

Export your CloudGPU API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Create a `ChatModel` pointing to `https://api.cloudgpu.app/v1` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```java
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;

public class CloudGpuExample {
    public static void main(String[] args) {
        ChatModel model = OpenAiChatModel.builder()
                .baseUrl("https://api.cloudgpu.app/v1")
                .apiKey(System.getenv("CLOUDGPU_API_KEY"))
                .modelName("<model-id>")
                .build();

        String answer = model.chat("Explain KV cache memory scaling in two sentences.");
        System.out.println(answer);
    }
}
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For dedicated throughput, private workloads, or custom fine-tuned weights:

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `OpenAiChatModel.builder()` (or `OllamaChatModel` from `langchain4j-ollama`) at your rented instance:
   - **vLLM:** `.baseUrl("http://<your-instance-host>:<port>/v1").apiKey("EMPTY")`
   - **Ollama (OpenAI-compatible):** `.baseUrl("http://<your-instance-host>:<port>/v1").apiKey("ollama")`
4. Destroy the GPU instance when your job or environment is no longer needed so billing stops immediately.

## Troubleshooting

- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is exported in the JVM process environment and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
- **Timeouts on long generations:** Increase `.timeout(Duration.ofSeconds(120))` on `OpenAiChatModel.builder()` when running reasoning models or long contexts.
