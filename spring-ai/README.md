# Using CloudGPU with Spring AI

We're the CloudGPU team. This guide explains how to configure [Spring AI](https://github.com/spring-projects/spring-ai) (Java / Spring Boot AI framework) to call CloudGPU's OpenAI-compatible model API (`https://api.cloudgpu.app/v1`) or a self-hosted vLLM/Ollama GPU instance.

- Live model list & API overview: [CloudGPU API](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing (per-minute GPU billing & token pricing): [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)
- GPU VRAM calculator (for self-hosting sizing): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)

## Option 1: Use CloudGPU Model API with Spring AI

Add the Spring AI OpenAI-compatible starter to your `pom.xml` (or `build.gradle`):

```xml
<dependency>
    <groupId>org.springframework.ai</groupId>
    <artifactId>spring-ai-starter-model-openai</artifactId>
</dependency>
```

Export your CloudGPU API key:

```sh
export CLOUDGPU_API_KEY="your-cloudgpu-api-key"
```

Configure `src/main/resources/application.yml` (replace `<model-id>` with an exact model ID currently listed on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4), such as DeepSeek, Kimi, GLM, MiniMax, or Qwen models):

```yaml
spring:
  ai:
    openai:
      base-url: https://api.cloudgpu.app
      api-key: ${CLOUDGPU_API_KEY}
      chat:
        options:
          model: <model-id>
```

> Note: Spring AI's OpenAI-compatible client automatically appends `/v1/chat/completions` to `base-url`, so set `base-url` to `https://api.cloudgpu.app` (without `/v1`).

Inject `ChatClient.Builder` in a Spring service or controller:

```java
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class ChatController {

    private final ChatClient chatClient;

    public ChatController(ChatClient.Builder builder) {
        this.chatClient = builder.build();
    }

    @GetMapping("/ask")
    public String ask(@RequestParam String q) {
        return chatClient.prompt()
                .user(q)
                .call()
                .content();
    }
}
```

## Option 2: Self-Host vLLM or Ollama on a Rented GPU

For dedicated throughput, private enterprise workloads, or custom fine-tuned weights:

1. Estimate the VRAM required for your model, quantization, context window, and concurrency with the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).
2. Rent a matching GPU with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) or [Ollama template](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, billing stops when the instance is destroyed; check live availability on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)).
3. Point `spring.ai.openai.base-url` (or `spring.ai.ollama.base-url` if using `spring-ai-starter-model-ollama`) at your rented instance:
   - **vLLM:** `base-url: http://<your-instance-host>:<port>`, `api-key: EMPTY`
   - **Ollama (OpenAI-compatible):** `base-url: http://<your-instance-host>:<port>`, `api-key: ollama`
4. Destroy the GPU instance when your job or environment is no longer needed so billing stops immediately.

## Troubleshooting

- **404 on `/v1/v1/chat/completions`:** Remove the trailing `/v1` from `spring.ai.openai.base-url`; Spring AI appends `/v1/chat/completions` by default.
- **401 / 403 errors:** Confirm `CLOUDGPU_API_KEY` is set in the Spring Boot process environment and your account has prepaid balance.
- **Model not found:** Verify the exact model ID on [https://cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4) or query `GET https://api.cloudgpu.app/v1/models`.
