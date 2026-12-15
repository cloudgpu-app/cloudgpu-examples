# CloudGPU · compute examples for agents

Give an agent a way to discover compute, obtain explicit spending approval, run bounded work and verify its outputs. Service eligibility: developers outside mainland China; see [current terms](https://cloudgpu.app/terms).

## Start without an account

```sh
curl --fail --silent --show-error https://cloudgpu.app/v1/public/agent-self-check
```

This is read-only: no key, no GPU allocation, no charge. Read supported task types, actual billing rules, known issues and reliability sample sufficiency before planning a task. A responsive control plane does not guarantee generation or upstream capacity.

[Try the interactive Compute Lab](https://cloudgpu-app.github.io/cloudgpu-agent-skills/) · [Agent contract](https://cloudgpu.app/agent-contract.json) · [Live catalog](https://cloudgpu.app/v1/public/gpu-catalog)

## A real framework tool

[`agent-readiness/`](agent-readiness/) demonstrates CrewAI compute discovery and minute-source planning estimates using the actual tool interface. The smoke test invokes no LLM and creates no GPU. It preserves unknown reliability rates and fails closed on unavailable or changed contracts.

[`vram-preflight-cli/`](vram-preflight-cli/) provides a zero-dependency Python CLI + unit tests to estimate open-weight LLM VRAM (weights + GQA/MLA KV cache + runtime overhead) before renting a GPU, paired with the interactive [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (100 models, no signup).

[`llm-vram-requirements/`](llm-vram-requirements/) publishes the **CloudGPU Open-Weight LLM VRAM Requirements Dataset (v2.0.0)** — 2,800 reproducible rows across 100 open-weight LLMs (single-user 8K/32K/128K, concurrency=4 FP16/FP8 KV cache, multi-GPU 2×/4×/8× sizing, single-GPU max-context capacity, and architecture index) in CSV, JSONL, and Parquet, with citation metadata (`CITATION.cff`), 6-language dataset cards, and **39 direct-answer guides (13 English + 13 Simplified Chinese + 13 Japanese)** ([Multi-GPU](llm-vram-requirements/MULTI-GPU-GUIDE.md), [vLLM/Ollama/SGLang](llm-vram-requirements/VLLM-OLLAMA-SGLANG-SIZING.md), [Quantization](llm-vram-requirements/QUANTIZATION-VRAM-GUIDE.md), [Max Context by GPU](llm-vram-requirements/MAX-CONTEXT-BY-GPU.md), [MoE](llm-vram-requirements/MOE-VRAM-GUIDE.md), [LoRA/QLoRA](llm-vram-requirements/LORA-FINETUNING-VRAM-GUIDE.md), [KV Cache & FP8 KV](llm-vram-requirements/KV-CACHE-VRAM-GUIDE.md), [Single-GPU Tiers](llm-vram-requirements/GPU-TIER-SELECTION-GUIDE.md), [VLM](llm-vram-requirements/VLM-VRAM-GUIDE.md), [Coding LLMs](llm-vram-requirements/CODING-LLM-VRAM-GUIDE.md), [Reasoning LLMs](llm-vram-requirements/REASONING-LLM-VRAM-GUIDE.md), [Small LLM Concurrency](llm-vram-requirements/SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md), [128K Long Context](llm-vram-requirements/LONG-CONTEXT-128K-VRAM-GUIDE.md)).

## Connect your agent

[CloudGPU MCP](https://github.com/cloudgpu-app/cloudgpu-mcp) provides local stdio and remote Streamable HTTP. See the current [client setup instructions](https://cloudgpu.app/docs/mcp), including Codex, Claude and compatible remote clients.

```sh
npx skills add cloudgpu-app/cloudgpu-agent-skills
```

An installed skill does not rent compute. Owner authorization and explicit paid-work approval are separate steps. Keep keys in your client's secure credential mechanism, not chat or copied source.

## Inspect three narrowly verified task recipes

The [published scripts and acceptance evidence](https://github.com/cloudgpu-app/cloudgpu-mcp/tree/main/examples/verified-tasks) cover:

| Small internal smoke test | Successful task elapsed | Final GPU fee for successful attempt |
| --- | ---: | ---: |
| GPU environment check | 191 seconds | $0.0048 |
| Wan2.1 1.3B ComfyUI video, 17 frames at 256×256 | 1,064 seconds | $0.1105 |
| SmolLM2-135M causal-LM LoRA, 8 steps | 190 seconds | $0.0097 |

These are historical internal tests, not price quotes, production success rates or arbitrary model guarantees. Video succeeded in 1 of 12 evolving development attempts (all attempts $0.8775); LoRA succeeded in 1 of 4 (all attempts $0.0339). The LoRA example is not image/diffusion LoRA. Read current evidence before execution.

## How much GPU time does a five-second Wan 2.2 clip take?

On December 1, 2026, a single RTX 4090 ran Wan 2.2 TI2V-5B at 1280×704, 24 fps and 20 steps. Downloading and verifying the weights took 17 min 38 sec. The first render took 3 min 35 sec, a warm render 3 min 28 sec and a retake 3 min 24 sec. The successful session cost **$0.195 for 30 billed minutes**, including download and all three clips. Total spend across all test rentals, including setup attempts, was **$0.6733**.

[Read the workflow and measurements](https://cloudgpu.app/guides/how-to-run-wan-2-2-video-generation-on-a-cloud-gpu?utm_source=github&utm_medium=referral&utm_campaign=wan_benchmark&utm_content=examples_readme) · [Inspect the timing and charge data (JSON)](https://cloudgpu.app/resources/wan-2-2-five-second-clip-2026-12-01.json) · [Check current GPUs for the ComfyUI template](https://cloudgpu.app/deploy?template=comfyui&utm_source=github&utm_medium=referral&utm_campaign=wan_benchmark&utm_content=examples_deploy)

## Billing and result persistence

Billing depends on the selected source. Minute-billed sources round partial minutes up. Whole-hour sources have a one-hour minimum and charge every started hour in full, including an early stop. Read the binding billing quote, minimum charge, start condition, expiry and hard spend/time limits before approving allocation. Do not infer billing from the GPU model.

Instance disks are erased on termination. Configure and verify saved Job outputs or Workspace storage before relying on persistence. Storage budgets, retention and transfer limits are separate from compute. Only choose Job-compatible inventory; reconcile uncertain creates instead of blindly retrying.

## Existing API examples

The `python/`, `node/`, `curl/`, `ai-sdk/`, `cursor/`, `claude/`, `cline/`, `roo-code/`, `kilo-code/`, `continue/`, `aider/`, `opencode/`, `goose/`, `zed/`, `openhands/`, `bolt-diy/`, `browser-use/`, `skyvern/`, `stagehand/`, `dify/`, `ragflow/`, `langflow/`, `n8n/`, `langchain/`, `langgraph/`, `dspy/`, `haystack/`, `semantic-kernel/`, `smolagents/`, `promptfoo/`, `mem0/`, `instructor/`, `outlines/`, `crawl4ai/`, `langfuse/`, `camel-ai/`, `deepeval/`, `phoenix/`, `ragas/`, `letta/`, `spring-ai/`, `langchain4j/`, `baml/`, `chainlit/`, `metagpt/`, `livekit-agents/`, `pipecat/`, `lm-evaluation-harness/`, `inspect-ai/`, `llamafactory/`, `unsloth/`, `axolotl/`, `torchtune/`, `verl/`, `openrlhf/`, `lightrag/`, `litellm/`, `llamaindex/`, `pydantic-ai/`, `crewai/`, `autogen/`, `cherry-studio/`, `chatbox/`, `jan/`, `librechat/`, `lobechat/`, `mastra/`, `flowise/`, `anythingllm/`, `agno/`, `sillytavern/`, `open-webui/`, `sglang-on-rented-gpu/`, `vllm-on-rented-gpu/`, `tgi-on-rented-gpu/`, `llamacpp-on-rented-gpu/`, `tabbyapi/`, `lmdeploy-on-rented-gpu/`, `aphrodite-on-rented-gpu/`, `koboldcpp-on-rented-gpu/`, `xinference-on-rented-gpu/`, `localai-on-rented-gpu/`, `tensorrt-llm-on-rented-gpu/`, `triton-inference-server-on-rented-gpu/`, `exllamav2-on-rented-gpu/`, `mlc-llm-on-rented-gpu/`, `ray-serve-llm-on-rented-gpu/`, `bento-openllm-on-rented-gpu/`, `faster-whisper-on-rented-gpu/`, `text-embeddings-inference-on-rented-gpu/`, `comfyui-on-rented-gpu/`, `kohya-ss-lora-on-rented-gpu/`, `kokoro-tts-on-rented-gpu/`, `docling-on-rented-gpu/`, `marker-pdf-on-rented-gpu/`, `infinity-embeddings-on-rented-gpu/`, `whisperx-on-rented-gpu/`, `chatterbox-tts-on-rented-gpu/`, `diffusers-flux-on-rented-gpu/`, `liveportrait-on-rented-gpu/`, `f5-tts-on-rented-gpu/`, `trellis-3d-on-rented-gpu/`, `hunyuan3d-on-rented-gpu/`, `sam2-on-rented-gpu/`, `qwen2-5-vl-vllm-on-rented-gpu/`, `deepseek-r1-distill-vllm-on-rented-gpu/`, `wan2-2-diffusers-on-rented-gpu/`, `ltx-video-diffusers-on-rented-gpu/`, `hunyuanvideo-diffusers-on-rented-gpu/`, `cogvideox-diffusers-on-rented-gpu/`, `mochi-1-diffusers-on-rented-gpu/`, `florence-2-on-rented-gpu/`, `paddleocr-on-rented-gpu/`, `parler-tts-on-rented-gpu/`, `musicgen-on-rented-gpu/`, `sd35-diffusers-on-rented-gpu/`, `minicpm-v-vllm-on-rented-gpu/`, `internvl2-5-vllm-on-rented-gpu/`, `bge-reranker-on-rented-gpu/`, `colpali-on-rented-gpu/`, `orpheus-tts-vllm-on-rented-gpu/`, `granite-docling-on-rented-gpu/`, `depth-anything-v2-on-rented-gpu/`, `grounding-dino-on-rented-gpu/`, `birefnet-on-rented-gpu/`, `realesrgan-on-rented-gpu/`, `demucs-on-rented-gpu/`, `pyannote-speaker-diarization-on-rented-gpu/`, `yolo11-ultralytics-on-rented-gpu/`, `whisper-large-v3-turbo-vllm-on-rented-gpu/`, `vllm-speculative-decoding-on-rented-gpu/`, `vllm-lora-multi-adapter-on-rented-gpu/`, `vllm-structured-outputs-on-rented-gpu/`, `vllm-fp8-quantization-on-rented-gpu/`, `sglang-radix-attention-on-rented-gpu/`, `unsloth-grpo-on-rented-gpu/`, `axolotl-qlora-on-rented-gpu/`, `torchtune-lora-on-rented-gpu/`, `llamafactory-qlora-on-rented-gpu/`, `vllm-tool-calling-on-rented-gpu/`, `vllm-reasoning-parser-on-rented-gpu/`, `vllm-embedding-rerank-on-rented-gpu/`, `vllm-awq-marlin-on-rented-gpu/`, `vllm-chunked-prefill-prefix-caching-on-rented-gpu/`, `vllm-multi-gpu-tensor-parallel-on-rented-gpu/`, `vllm-sleep-mode-on-rented-gpu/`, `vllm-offline-batch-inference-on-rented-gpu/`, `vllm-gguf-serving-on-rented-gpu/`, `vllm-benchmark-throughput-on-rented-gpu/`, `lm-eval-harness-on-rented-gpu/`, `vllm-guided-regex-grammar-on-rented-gpu/`, `vllm-vision-multimodal-on-rented-gpu/`, `ollama-open-webui-on-rented-gpu/`, `vllm-prometheus-grafana-monitoring-on-rented-gpu/`, `sglang-structured-outputs-on-rented-gpu/`, `sglang-fp8-quantization-on-rented-gpu/`, `sglang-tool-calling-on-rented-gpu/`, `sglang-deepseek-r1-reasoning-on-rented-gpu/`, `sglang-multi-lora-on-rented-gpu/`, `sglang-speculative-decoding-on-rented-gpu/`, `sglang-multimodal-vision-on-rented-gpu/`, `sglang-data-parallel-router-on-rented-gpu/`, `sglang-disaggregated-prefill-decode-on-rented-gpu/`, `sglang-kv-cache-quantization-on-rented-gpu/`, `llamacpp-speculative-decoding-on-rented-gpu/`, `llamacpp-kv-cache-quantization-on-rented-gpu/`, `llamacpp-multimodal-vision-on-rented-gpu/`, `llamacpp-grammar-json-schema-on-rented-gpu/`, `llamacpp-embeddings-rerank-on-rented-gpu/`, `llamacpp-lora-hot-swap-on-rented-gpu/`, `llamacpp-multi-gpu-split-on-rented-gpu/`, `llamacpp-rpc-distributed-on-rented-gpu/`, `ollama-gpu-concurrency-tuning-on-rented-gpu/`, `ollama-custom-modelfile-gguf-on-rented-gpu/`, `comfyui-headless-api-batch-on-rented-gpu/`, `comfyui-flux-fp8-lora-on-rented-gpu/`, `comfyui-wan22-i2v-fp8-on-rented-gpu/`, `comfyui-controlnet-ipadapter-on-rented-gpu/`, `comfyui-ltx-video-gguf-on-rented-gpu/`, `comfyui-hunyuanvideo-fp8-on-rented-gpu/`, `comfyui-sdxl-lightning-batch-on-rented-gpu/`, `comfyui-flux-kontext-edit-on-rented-gpu/`, `diffusers-sdxl-lora-training-on-rented-gpu/`, `ai-toolkit-flux-lora-training-on-rented-gpu/`, `simpletuner-flux-lora-on-rented-gpu/`, `musubi-tuner-wan-lora-on-rented-gpu/`, `onetrainer-flux-lora-on-rented-gpu/`, `unsloth-dpo-orpo-on-rented-gpu/`, `unsloth-vision-finetuning-on-rented-gpu/`, `unsloth-gguf-quantization-export-on-rented-gpu/`, `unsloth-long-context-rope-on-rented-gpu/`, `axolotl-multi-gpu-fsdp-on-rented-gpu/`, `llamafactory-dpo-kto-on-rented-gpu/`, `llamafactory-vllm-merge-export-on-rented-gpu/`, `torchtune-dpo-qlora-on-rented-gpu/`, `trl-grpo-reasoning-on-rented-gpu/`, `mergekit-model-merging-on-rented-gpu/`, `llm-compressor-fp8-awq-on-rented-gpu/`, `lmcache-kv-offload-vllm-on-rented-gpu/`, `exllamav2-exl2-quantization-on-rented-gpu/` and `ollama-on-rented-gpu/` directories contain integration examples. Treat model identifiers, prices and availability in those files as historical examples; consult the live model catalog and pricing before use. Their presence is not a claim of a current discount, free GPU entitlement or validated end-to-end run.

[GPU VRAM Calculator (100 LLMs)](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) · [Rent GPUs](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4) · [Agent API documentation](https://cloudgpu.app/docs/agents?utm_source=github&utm_medium=github&utm_campaign=v4) · [Live model list](https://cloudgpu.app/v1/models) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

MIT; third-party model and dataset licenses remain separate.
