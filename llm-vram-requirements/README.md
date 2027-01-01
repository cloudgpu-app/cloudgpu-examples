---
license: mit
task_categories:
  - text-generation
language:
  - en
  - zh
  - ja
  - id
  - ar
  - hi
tags:
  - llm
  - vram
  - gpu
  - inference
  - hardware-sizing
  - cloudgpu
size_categories:
  - n<1K
pretty_name: CloudGPU Open-Weight LLM VRAM Requirements Dataset (100 Models)
---

# CloudGPU Open-Weight LLM VRAM Requirements Dataset (100 Models)

### How many output tokens can GLM-4.5 generate after a 120K prompt?

With 122,880 input tokens including formatting, the [configured window](https://huggingface.co/zai-org/GLM-4.5/raw/main/config.json) leaves 131,072 − 122,880 = **8,192 positions** for output. At 16-bit cache precision, those extra positions add 46 GiB ÷ 16 = 2.875 GiB per sequence. Runtime limits can reduce the output budget.

### Can Hermes 3 70B use a full 128K window on a 48 GiB GPU with 4-bit weights?

No. For one sequence, the [estimate](https://cloudgpu.app/vram/hermes-3-llama-3-1-70b) reaches **78.06** at 131,072 tokens. Even 32,768 tokens need **48.06** in calculator units: 35.3 for weights, 2.76 for overhead and 10 for the 16-bit KV cache. At 8,192 tokens the estimate falls to **40.56**. The [configuration](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-70B/raw/main/config.json) has 80 layers, 8 KV heads and 128 elements per head. Keys and values together cost 80 × 8 × 128 × 2 × 2 bytes = 320 KiB per token. Budget for both prompt and output and leave runtime headroom.

### Does Hermes 3 Llama 3.1 8B fit a 16 GiB card at 128K with 4-bit weights?

No. For one sequence, the 16-bit KV cache alone uses **16 GiB** at 131,072 tokens. The [configuration](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B/raw/main/config.json) gives 32 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes = 128 KiB per token. At 32,768 tokens the cache uses 4 GiB. The [calculator estimate](https://cloudgpu.app/vram/hermes-3-llama-3-1-8b) rises from **9.2 to 21.2** in calculator units as the cache grows by 12 GiB. Both estimates include 4 for weights and 1.2 for overhead.

### Can a 24 GiB GPU handle Devstral Small 2505 at 128K with 4-bit weights?

The [single-sequence estimate](https://cloudgpu.app/vram/devstral-small-24b) is **33.6** in calculator units at 131,072 tokens, exceeding a 24-unit budget by 9.6. At 32,768 tokens it is **18.6**, leaving 5.4. The [configuration](https://huggingface.co/mistralai/Devstral-Small-2505/raw/main/config.json) has 40 layers, 8 KV heads and 128 elements per head. With two 16-bit tensors per layer, that costs 160 KiB per token. Moving from 32K to 128K adds 15 GiB of cache while weights (12) and overhead (1.6) stay fixed. Both lengths fit the configured window.

### Can GLM-4-32B-0414 take a 32K prompt and generate 4K more tokens?

No. The [configuration](https://huggingface.co/zai-org/GLM-4-32B-0414/raw/main/config.json) allows 32,768 positions. Reserve 4,096 for generation and the formatted prompt can use **28,672 tokens**, including special tokens. At 32,768 total tokens, one sequence uses 61 layers × 2 KV heads × 128 elements × 2 tensors × 2 bytes × 32,768 = 1.90625 GiB of 16-bit KV cache. The [4-bit estimate](https://cloudgpu.app/vram/glm-4-32b) is **19.71** in calculator units (16 weights + 1.91 cache + 1.8 overhead). The 131,072-token rows are extrapolations beyond the configured window.

### How much KV cache does Mistral NeMo 12B need at 128K?

One 131,072-token sequence needs **20 GiB** of 16-bit KV cache, up from **5 GiB** at 32,768 tokens. The [model configuration](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/raw/main/config.json) gives 40 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes = 160 KiB per token. With 4-bit weights, the [estimate](https://cloudgpu.app/vram/mistral-nemo-12b) rises from 12.4 to 27.41 in calculator units. A 24 GiB card falls short at 128K even though the sequence fits the configured window. The calculator uses unrounded weights internally.

### Can GPT-OSS-20B fit 128K tokens on a 16 GiB card with 4-bit weights?

The [dataset estimate](https://cloudgpu.app/vram/gpt-oss-20b) exceeds 16 GB at 131,072 tokens. One sequence needs 10.5 for weights + 1.52 for overhead + 6 for KV cache = **18.02** in calculator units. At 32,768 tokens the estimate is **13.53**. The full cache uses 24 layers × 8 KV heads × 64 elements × 2 tensors × 2 bytes = 48 KiB per token. The [configuration](https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json) assigns 12 layers to a 128-token sliding window. Retaining just that window on those layers reduces the 128K cache to 3 GiB + 3 MiB, leaving less than one calculator unit of margin. Check the runtime’s actual allocation before relying on that margin.

### Why does GPT-OSS-120B show 9 GiB of KV cache at 128K?

The [calculator](https://cloudgpu.app/vram/gpt-oss-120b) budgets all 36 layers at full length for one sequence with 16-bit cache. That gives 36 × 8 KV heads × 64 elements × 2 tensors × 2 bytes × 131,072 tokens = **9 GiB**. The [configuration](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json) allows 131,072 positions but alternates 18 full layers with 18 sliding layers. If the runtime retains only 128 tokens per sliding layer, the payload becomes 4.5 GiB + 4.5 MiB before allocator overhead. Check cache retention before using the 71.32 GB four-bit estimate as a deployment budget.

### Can DeepSeek-R1-Distill-Llama-8B run at 128K on a 16 GiB GPU?

The 16-bit KV cache alone fills 16 GiB at 131,072 tokens for one sequence. The [configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/raw/main/config.json) gives 32 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes per token, or 128 KiB per token. With 4-bit weights, the [estimate](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) rises from 9.2 at 32K to 21.2 at 128K in dataset units (4 for weights, 16 for cache and 1.2 for overhead).

### How much VRAM does R1 Distill Qwen 7B need at 32K with 4-bit weights?

A single 32,768-token sequence needs an estimated **6.74 GB** in calculator units. The estimate combines 3.8 GB of weights, 1.75 GiB of 16-bit KV cache and 1.19 GB of overhead. The [model configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json) gives 28 layers × 4 KV heads × 128 elements × 2 tensors × 2 bytes, or 56 KiB per token. At 131,072 tokens the cache reaches 7 GiB and the total rises to 11.99 GB. [Model estimates](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b)

### Can R1 Distill Qwen 14B fit a 32K sequence on a 16 GB GPU at 4-bit precision?

The calculator estimates **14.77 GB** for one 32,768-token sequence, leaving 1.23 GB on a 16 GB GPU. It adds 7.4 GB of weights, 6 GiB of 16-bit KV cache and 1.37 GB of overhead in calculator units. The [configuration](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B/raw/main/config.json) uses 48 layers and eight KV heads of width 128. At 131,072 tokens the cache quadruples to 24 GiB and the estimate reaches 32.77 GB. [Model estimates](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b)

### How much KV cache does GLM-4.5 need at 128K with 4-bit weights?

One 131,072-token sequence uses **46 GiB** of 16-bit KV cache. The [official configuration](https://huggingface.co/zai-org/GLM-4.5/raw/main/config.json) specifies 92 layers, 8 KV heads and 128 elements per head. Multiplying 92 × 8 × 128 × 2 tensors × 2 bytes × 131,072 gives 49,392,123,904 bytes. At 32,768 tokens the cache uses 11.5 GiB. The extra 34.5 GiB raises the [calculator estimate](https://cloudgpu.app/vram/glm-4-5) from 198.88 to 233.38 in dataset units.

### Can Phi-4 use a 32K sequence if I have 38.12 GB of VRAM?

The [Phi-4 configuration](https://huggingface.co/microsoft/phi-4/raw/main/config.json) caps the sequence at 16,384 positions. A 32,768-token sequence doubles that limit. The 38.12 GB estimate adds 29.4 GB of 16-bit weights, 6.25 GiB of KV cache and 2.47 GB of overhead in calculator units. At 8,192 tokens the estimate is 33.43 GB, leaving 8,192 positions for generation if the input includes all formatting. [Phi-4 estimates](https://cloudgpu.app/vram/phi-4-14b)

### Why does R1 Distill Llama 70B use 2 GiB more KV cache than Qwen 32B at 32K?

For one 32,768-token sequence, [Llama 70B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B/raw/main/config.json) uses 10 GiB and [Qwen 32B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B/raw/main/config.json) uses 8 GiB with a 16-bit cache. The 16 extra layers account for the difference. Each layer stores 8 KV heads × 128 elements × 2 tensors × 2 bytes × 32,768 tokens, or 128 MiB. Both configurations allow 131,072 total positions. [Qwen 32B estimates](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) · [Llama 70B estimates](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b)

### How much VRAM does Mistral Small 3.1 24B need at 32K with 4-bit weights?

The single-sequence estimate is **18.6 GB**. The calculator adds 12 GB for weights, 5 GiB for KV cache and 1.6 GB for overhead using its mixed units. The cache uses 40 layers × 8 KV heads × 128 elements × 2 tensors × 2 bytes × 32,768 tokens. At 131,072 tokens the cache reaches 20 GiB and the estimate rises to 33.6 GB. The [text configuration](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/raw/main/config.json) allows 131,072 positions including output. Reserve space for generated tokens and any image tokens. [Model estimates](https://cloudgpu.app/vram/mistral-small-3-1-24b)

### Why does a 4-bit DeepSeek-R1 or V3.1 estimate still include 8.58 GiB of cache at 128K?

The 4-bit setting applies to weights. With one 131,072-token sequence, the calculator stores a 512-element latent and 64 rotary elements per layer in 16-bit precision. Across 61 layers that gives 61 × (512 + 64) × 2 × 131,072 bytes, or 8.58 GiB rounded. An engine that expands keys and values can use more. The dataset estimates 361.85 GB total including 335.50 GB of weights and overhead, using the calculator’s mixed GB/GiB convention.

Both [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/raw/main/config.json) and [V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/raw/main/config.json) specify 163,840 positions. That leaves 32,768 positions after 131,072 tokens including the chat template, subject to runtime limits. [R1 sizing](https://cloudgpu.app/vram/deepseek-r1) · [V3.1 sizing](https://cloudgpu.app/vram/deepseek-v3-1)

### How much VRAM does Qwen3-Coder-30B-A3B-Instruct need at 128K?

We are the CloudGPU team. For one 131,072-token sequence with 8-bit weights and a 16-bit KV cache, we estimate **45.02 GB**. The calculator uses 30.50 GB for resident weights, 12 GiB for the cache and 2.525 GB for overhead. It adds the displayed GB and GiB quantities numerically and rounds the total to two decimals. At 32,768 tokens the estimate is **36.02 GB**. Extending the sequence adds 9 GiB of cache. The estimate assumes all experts reside on the GPU. [Model estimates](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

Both the 30B-A3B and 480B-A35B Instruct configurations specify 262,144 positions. A 131,072-token input leaves room for up to 131,072 additional tokens including formatting and generation. At the same 131,072-token length, the 480B-A35B model uses an estimated 31 GiB of 16-bit KV cache per sequence. [30B-A3B configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/raw/main/config.json) · [480B-A35B configuration](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct/raw/main/config.json)

### Does a 128K sequence fit the default Qwen2.5-VL context window?

We are the CloudGPU team. The 7B, 32B and 72B Instruct configurations each specify **128,000 positions**. The dataset uses **131,072 tokens** for 128K, which exceeds that limit by **3,072 tokens**. With 4,096 tokens reserved for generation, the input budget is **123,904 tokens** including visual tokens, instructions and formatting. Use the processor's token count after image preprocessing. [7B configuration](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/raw/main/config.json) · [32B configuration](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct/raw/main/config.json) · [72B configuration](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct/raw/main/config.json)

For Qwen2.5-VL-7B-Instruct with one sequence, 8-bit weights and a 16-bit KV cache, the calculator estimates **11.46 GB at 32,768 tokens**. The calculator adds 8.30 GB of weights, 1.75 GiB of KV cache and 1.415 GB of overhead before rounding the total. Image processing can require additional memory. [Model estimates](https://cloudgpu.app/vram/qwen2-5-vl-7b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

### Can Qwen2.5-Coder-7B-Instruct fit a 32K coding session on a 12 GB GPU?

We are the CloudGPU team. For a single 32,768-token sequence with 8-bit weights and FP16 KV cache, the estimated requirement is **10.73 GB**. That leaves **1.27 GB** of estimated headroom on a 12 GB GPU. The calculator counts 7.60 GB of weights, 1.75 GiB of KV cache and 1.38 GB of overhead. At 4-bit weight precision, the estimate drops to **6.74 GB**. [Model page](https://cloudgpu.app/vram/qwen2-5-coder-7b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

The default window allows 32,768 tokens including generated code. Reserving 8,192 tokens for the reply leaves 24,576 for instructions, source files and formatting. The 131,072-token estimates exceed the checked window for all four configurations reviewed on 2026-12-31. [Coder 7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/raw/main/config.json) · [Coder 14B](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct/raw/main/config.json) · [Coder 32B](https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct/raw/main/config.json) · [72B Instruct](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/raw/main/config.json)

### How much VRAM does Qwen2.5-7B-Instruct need for a 32K conversation?

We are the CloudGPU team. With one sequence, 8-bit weights and an FP16 KV cache, the 32,768-token estimate is **10.73 GB**. The calculator adds 7.60 GB of weights, 1.75 GiB of KV cache and 1.38 GB of overhead. At 8,192 tokens the estimate is **9.42 GB**. With a 4,096-token reply budget, the configured window allows 28,672 input tokens including chat formatting. [Model estimates](https://cloudgpu.app/vram/qwen2-5-7b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

The three Instruct configurations checked on 2026-12-31 each specify 32,768 positions. Their 131,072-token scenarios exceed that limit. Filter by `context_status` to identify the 18 scenarios within the configured window across these three models. [3B configuration](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json) · [7B configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json) · [32B configuration](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/raw/main/config.json)

### Can Qwen3-0.6B run 128K just because the memory estimate fits?

No. We are the CloudGPU team. The [model configuration](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) checked on 2026-12-31 sets a 40,960-token limit. The 131,072-token scenario exceeds it by 90,112 tokens. Filter out `above_config_limit` for stock deployments. `within_config_limit` checks length only. `unchecked` means the limit still needs verification. [Model details](https://cloudgpu.app/vram/qwen3-0-6b) · [Calculator](https://cloudgpu.app/gpu-vram-calculator)


**English** | [简体中文](./README.zh.md) | [日本語](./README.ja.md) | [Bahasa Indonesia](./README.id.md) | [العربية](./README.ar.md) | [हिन्दी](./README.hi.md) | [Multi-GPU Guide (2×/4×/8×)](./MULTI-GPU-GUIDE.md) | [vLLM / Ollama / SGLang Sizing](./VLLM-OLLAMA-SGLANG-SIZING.md) | [Quantization VRAM Guide (FP16/INT8/INT4)](./QUANTIZATION-VRAM-GUIDE.md) | [Max Context by GPU](./MAX-CONTEXT-BY-GPU.md) | [MoE VRAM Guide](./MOE-VRAM-GUIDE.md) | [LoRA / QLoRA Fine-Tuning Guide](./LORA-FINETUNING-VRAM-GUIDE.md) | [KV Cache & FP8 KV Guide](./KV-CACHE-VRAM-GUIDE.md) | [Single-GPU Tier Selection](./GPU-TIER-SELECTION-GUIDE.md) | [VLM VRAM Guide](./VLM-VRAM-GUIDE.md) | [Coding LLM VRAM Guide](./CODING-LLM-VRAM-GUIDE.md) | [Reasoning LLM VRAM Guide](./REASONING-LLM-VRAM-GUIDE.md) | [Small LLM Concurrency Guide](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md) | [128K Long-Context Guide](./LONG-CONTEXT-128K-VRAM-GUIDE.md) | [AI Citation FAQ](./AI-CITATION-FAQ.md) | [OOM Troubleshooting](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md) | [Tensor Parallelism (TP=2/4/8)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.md) | [Flagship VRAM Comparison](./FLAGSHIP-LLM-VRAM-COMPARISON.md) | [24GB vs 32GB Consumer GPU](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.md) | [L40S 48GB Guide](./L40S-48GB-LLM-VRAM-GUIDE.md) | [Batch & Concurrency Scaling](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.md) | [FP8 KV Cache Savings Benchmark](./FP8-KV-CACHE-SAVINGS-BENCHMARK.md) | [GGUF Q4/Q8/FP16 (Ollama)](./GGUF-Q4-Q8-VRAM-GUIDE.md) | [DeepSeek-R1 Family (1.5B–671B)](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.md) | [Qwen3 Family (Dense & MoE)](./QWEN3-FAMILY-VRAM-GUIDE.md) | [Llama 3 & 4 Family (1B–405B)](./LLAMA-3-AND-4-VRAM-GUIDE.md) | [Gemma 3 & Mistral/Mixtral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.md) | [Single 80GB GPU (A100 vs H100)](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.md) | [Single 141GB H200 GPU](./SINGLE-GPU-141GB-H200-LLM-GUIDE.md) | [Single 192GB B200 GPU](./SINGLE-GPU-192GB-B200-LLM-GUIDE.md) | [8× H100 vs H200 vs B200 Cluster](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md) | [Multi-GPU 4090 vs 5090](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.md) | [2×/4× A100/H100/H200/B200](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.md) | [Single RTX 3090 vs 4090 vs 5090](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.md) | [Single 48GB (4090 48GB vs L40S)](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.md) | [GPT-OSS-120B & 20B VRAM](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.md) | [GLM-4.5 & Kimi K2 VRAM](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.md) | [DeepSeek-V3 & V3.1 VRAM](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.md) | [VRAM by Parameter Size (≤4B–1T)](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.md) | [KV Cache Scaling (GQA vs MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.md) | [FP8 KV Savings Summary (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.md) | [Single-GPU Max Context Summary](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.md) | [Quantization Savings Summary](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.md) | [Dense vs MoE Architecture Summary](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.md) | [Multi-GPU Cluster Summary (2×/4×/8×)](./LLM-MULTI-GPU-SUMMARY-GUIDE.md) | [VRAM by Model Family](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.md) | [128K Long-Context Summary](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md) | [Context Growth Summary (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md) | [Concurrency Overhead Summary (1→4)](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md) | [Single-GPU Tier Coverage (24GB–192GB)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md) | [Concurrency=4 Tier Coverage (FP16 vs FP8 KV)](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md) | [VRAM Component Breakdown (Weights vs KV vs Overhead)](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md) | [Quantization GPU Downgrade Summary](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.md) | [FP8 KV GPU Downgrade Summary (c=4)](./LLM-FP8KV-DOWNGRADE-SUMMARY-GUIDE.md) | [VRAM Headroom Margin Summary](./LLM-HEADROOM-MARGIN-SUMMARY-GUIDE.md)

We are the **CloudGPU team** (`https://cloudgpu.app`). This open dataset provides reproducible GPU VRAM estimates—covering model weights, KV cache, runtime overhead, and recommended GPU configurations—for **100 popular open-weight LLMs** across **FP16/BF16 (16-bit)**, **FP8/INT8 (8-bit)**, and **INT4/AWQ/GPTQ/Q4 (4-bit)** precisions at **8K, 32K, and 128K** context lengths (**900 single-user rows** + **1,200 concurrency=4 FP16/FP8 KV cache rows** + **300 multi-GPU 2×/4×/8× sizing rows** + **300 single-GPU max-context capacity rows** + **100 model architecture index rows** + **54 GPU-tier fit summary rows** (`open_llm_vram_gpu_fit_summary.{csv,jsonl}`), available in **CSV, JSONL, and Parquet**), accompanied by **78 localized direct-answer guides** (13 topic guides × 6 languages: English, Simplified Chinese, Japanese, Bahasa Indonesia, Arabic, and Hindi) + [`AI-CITATION-FAQ.md`](./AI-CITATION-FAQ.md) in **v2.5.0**.

To regenerate `open_llm_vram_dataset.csv` and `open_llm_vram_dataset.jsonl` directly from the Hugging Face Space calculator (`../hf-vram-calculator-space/vram_calc.py`):

```bash
python3 generate_dataset.py
```

- **Interactive Calculator (6 languages):** [https://cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space:** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **Pricing (per-minute billing, 1-minute minimum, billing stops when destroyed):** [https://cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Live GPU Availability:** [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

### Can Qwen2.5-14B-Instruct handle 32K on a 24 GB GPU?

We are the CloudGPU team. For one 32,768-token sequence, the 8-bit estimate is **22.51 GB**, leaving **1.49 GB** on a 24 GB GPU. The estimate includes 14.77 GB of weights, 6.00 GiB of FP16 KV cache (the calculator uses 2³⁰ bytes per cache unit) and 1.74 GB of overhead. The same sequence needs an estimated **38.02 GB** with 16-bit weights and **14.75 GB** with 4-bit weights. These estimates use the configured 32,768-token window. [14B model estimates](https://cloudgpu.app/vram/qwen2-5-14b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

The 0.5B, 1.5B and 14B Instruct configurations specify 32,768 positions. At exactly 32,768 tokens, the prompt and generated output together consume the full window. Reserve space for the reply when sizing the prompt. The 131,072-token estimates exceed each configured limit by 98,304 tokens. Configurations checked on 2026-12-31 · [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/config.json) · [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json) · [14B](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json)

### How much VRAM do Qwen3-30B-A3B and Qwen3-32B need at 32K?

We are the CloudGPU team. For one 32,768-token sequence with FP16 weights and FP16 KV cache, the estimates are **68.05 GB for Qwen3-30B-A3B** and **77.88 GB for Qwen3-32B**. The 30B-A3B estimate includes all 30.5 billion resident parameters. Its weights use 61 GB, its cache uses 3 GB and overhead adds 4.05 GB. The 32B estimate includes 65.6 GB of weights, 8 GB of cache and 4.28 GB of overhead. [30B-A3B](https://cloudgpu.app/vram/qwen3-30b-a3b) · [32B](https://cloudgpu.app/vram/qwen3-32b) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

All three configurations below specify 40,960 tokens. Filter out `above_config_limit` when planning for default settings. The 131,072-token rows exceed the configured window by 90,112 tokens. [30B-A3B config](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) · [32B config](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) · [235B-A22B config](https://huggingface.co/Qwen/Qwen3-235B-A22B/raw/main/config.json)

### How much extra cache does Qwen3-14B need versus Qwen3-8B at 32K?

At 32,768 tokens, one sequence and FP16 KV, the extra four layers add **0.50 GiB** of cache (5.00 vs 4.50 GiB). Each layer stores keys and values for eight heads of 128 elements at two bytes per element. The [8B config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) and [14B config](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) both specify 40,960 tokens. Treat 131,072 as a memory simulation beyond that setting. [Calculate VRAM](https://cloudgpu.app/gpu-vram-calculator).

### Does a 128K VRAM estimate mean Qwen3-1.7B and Qwen3-4B support 128K by default?

Both configurations specify 40,960 tokens. A 131,072-token request exceeds that setting by 90,112 tokens. For one 32,768-token sequence with FP16 weights and cache, we estimate **8.07 GB for [Qwen3-1.7B](https://cloudgpu.app/vram/qwen3-1-7b)** and **13.90 GB for [Qwen3-4B](https://cloudgpu.app/vram/qwen3-4b)**. Filter the [CSV](./open_llm_vram_dataset.csv) by `context_status=within_config_limit` to select checked lengths. The 855 unchecked rows await configuration review.

Sources checked on 2026-12-31 · [1.7B configuration](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json) · [4B configuration](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) · [VRAM calculator](https://cloudgpu.app/gpu-vram-calculator)

## Quick Reference: High-Demand Models (8K Context, Concurrency = 1)

| Model | Precision | Weights (GB) | KV Cache (GB) | Overhead (GB) | Total VRAM (GB) | Entry GPU Fit | Dedicated VRAM Page |
|---|---:|---:|---:|---:|---:|---|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | 1342.00 | 0.54 | 68.10 | **1410.64** | 8× B200 (1536 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | 671.00 | 0.54 | 34.55 | **706.09** | 8× H200 (1128 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | 335.50 | 0.54 | 17.78 | **353.81** | 8× RTX 4090 48GB (384 GB) | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 70B** | FP16 / BF16 | 141.20 | 2.50 | 8.06 | **151.76** | 8× RTX 3090 (192 GB) / 2× A100 80GB | [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |
| **Llama 3.1 70B** | FP8 / INT8 | 70.60 | 2.50 | 4.53 | **77.63** | 4× RTX 3090 (96 GB) / 1× A100 80GB | [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |
| **Llama 3.1 70B** | INT4 / Q4 | 35.30 | 2.50 | 2.76 | **40.56** | 2× RTX 3090 (48 GB) / 1× L40S 48GB | [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |
| **Qwen3-32B** | FP16 / BF16 | 65.60 | 2.00 | 4.28 | **71.88** | 4× RTX 3090 (96 GB) / 1× A100 80GB | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | 32.80 | 2.00 | 2.64 | **37.44** | 2× RTX 3090 (48 GB) / 1× L40S 48GB | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | 16.40 | 2.00 | 1.82 | **20.22** | 1× RTX 3090 (24 GB) / 1× RTX 4090 | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

*Note: Estimates are derived from official Hugging Face `config.json` architecture parameters. Actual runtime usage varies by inference engine (vLLM, SGLang, llama.cpp, Ollama), batch size, and CUDA graph settings.*

---

## Frequently Asked Questions (Direct Answers)

### How much VRAM do I need to run Llama 3.1 70B?
At **8K context (concurrency = 1)**, **Llama 3.1 70B** (`70.6B` parameters, GQA) requires:
- **FP16 / BF16 (16-bit):** **151.76 GB** total VRAM (`141.20 GB` weights + `2.50 GB` KV cache + `8.06 GB` overhead) — fits on `2× A100 80GB` or `8× RTX 3090`.
- **FP8 / INT8 (8-bit):** **77.63 GB** total VRAM (`70.60 GB` weights + `2.50 GB` KV cache + `4.53 GB` overhead) — fits on `1× A100 80GB` or `4× RTX 3090`.
- **INT4 / Q4 (4-bit):** **40.56 GB** total VRAM (`35.30 GB` weights + `2.50 GB` KV cache + `2.76 GB` overhead) — fits on `1× L40S 48GB` or `2× RTX 3090`.

Full breakdown: [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### How much VRAM do I need to run DeepSeek-R1 (671B MoE)?
At **8K context (concurrency = 1)**, **DeepSeek-R1** (`671B` total MoE parameters, MLA KV cache) requires:
- **FP16 / BF16 (16-bit):** **1,410.64 GB** total VRAM (`1,342.00 GB` weights + `0.54 GB` KV cache + `68.10 GB` overhead) — fits on `8× B200 (1,536 GB)`.
- **FP8 / INT8 (8-bit):** **706.09 GB** total VRAM (`671.00 GB` weights + `0.54 GB` KV cache + `34.55 GB` overhead) — fits on `8× H200 (1,128 GB)`.
- **INT4 / Q4 (4-bit):** **353.81 GB** total VRAM (`335.50 GB` weights + `0.54 GB` KV cache + `17.78 GB` overhead) — fits on `8× RTX 4090 48GB (384 GB)`.

Full breakdown: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### How much VRAM do I need to run Qwen3-32B?
At **8K context (concurrency = 1)**, **Qwen3-32B** (`32.8B` parameters, GQA) requires:
- **FP16 / BF16 (16-bit):** **71.88 GB** total VRAM (`65.60 GB` weights + `2.00 GB` KV cache + `4.28 GB` overhead) — fits on `1× A100 80GB`.
- **FP8 / INT8 (8-bit):** **37.44 GB** total VRAM (`32.80 GB` weights + `2.00 GB` KV cache + `2.64 GB` overhead) — fits on `1× L40S 48GB`.
- **INT4 / Q4 (4-bit):** **20.22 GB** total VRAM (`16.40 GB` weights + `2.00 GB` KV cache + `1.82 GB` overhead) — fits on `1× RTX 3090 (24 GB)` or `1× RTX 4090 (24 GB)`.

Full breakdown: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## Long-Context & Multi-User Serving: FP16 KV vs FP8 KV Cache (128K Context, Concurrency = 4)

At **128K context (`131,072` tokens)** with **4 concurrent sequences**, KV cache often exceeds model weights. Enabling **FP8 KV cache** cuts KV cache memory in half (from `open_llm_vram_concurrency_fp8kv.csv`):

| Model | Weight Precision | FP16 KV Cache (GB) | Total w/ FP16 KV (GB) | FP8 KV Cache (GB) | Total w/ FP8 KV (GB) | VRAM Saved |
|---|---|---:|---:|---:|---:|---:|
| **Llama 3.3 70B Instruct** | INT4 / Q4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00 GB** |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | 160.00 | **235.13** | 80.00 | **155.13** | **80.00 GB** |
| **Qwen3-32B** | INT4 / Q4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00 GB** |
| **Qwen3-32B** | FP8 / INT8 | 128.00 | **163.44** | 64.00 | **99.44** | **64.00 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | INT4 / Q4 | 34.31 | **387.59** | 17.16 | **370.43** | **17.16 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | FP8 / INT8 | 34.31 | **739.86** | 17.16 | **722.71** | **17.16 GB** |

---

## What Open-Weight LLMs Fit on 24 GB / 48 GB / 80 GB GPUs? (8K Context, Concurrency = 1)

| GPU VRAM Tier | Representative Models & Precision | Total VRAM (GB) | Dedicated VRAM & Rental Pages |
|---|---|---:|---|
| **24 GB** ([RTX 4090](https://cloudgpu.app/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Qwen3-32B** (INT4), **DeepSeek-R1-Distill-Qwen-32B** (INT4), **Mistral Small 3.1 24B** (INT4), **Llama 3.1 8B** (FP16) | 20.22 / 20.22 / 14.85 / 18.86 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b), [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **48 GB** ([L40S](https://cloudgpu.app/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (INT4), **Llama 3.1 70B** (INT4), **Qwen3-32B** (FP8), **Qwen3-14B** (FP16) | 40.56 / 40.56 / 37.44 / 33.33 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b), [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **80 GB** ([A100 80GB](https://cloudgpu.app/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100 80GB](https://cloudgpu.app/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (FP8), **Llama 3.1 70B** (FP8), **Qwen3-32B** (FP16), **Mistral Small 3.1 24B** (FP16) | 77.63 / 77.63 / 71.88 / 52.65 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b), [llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |

Use the interactive [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) to test custom context lengths, batch sizes, and FP8 KV cache settings.

---

## Estimation Methodology

Every row in `open_llm_vram_dataset.csv` and `open_llm_vram_dataset.jsonl` follows the exact formula used by the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator):

1. **Model Weights (GB):**
   $$\text{Weights}_{\text{GB}} = \text{params\_b} \times \frac{\text{bits\_per\_param}}{8}$$
2. **KV Cache (GB):**
   - For standard GQA / MHA models: derived from `num_hidden_layers`, `num_key_value_heads`, `head_dim`, `context_length`, `concurrency`, and KV precision (FP16 by default, 2 bytes per element).
   - For Multi-Head Latent Attention (MLA) models (e.g., DeepSeek-V3 / DeepSeek-R1): derived from `num_hidden_layers`, `kv_lora_rank`, and `qk_rope_head_dim`.
3. **Runtime Overhead (GB):**
   $$\text{Overhead}_{\text{GB}} = 1.0 + 0.05 \times \text{Weights}_{\text{GB}}$$
4. **Total Estimated VRAM (GB):**
   $$\text{Total}_{\text{GB}} = \text{Weights}_{\text{GB}} + \text{KV Cache}_{\text{GB}} + \text{Overhead}_{\text{GB}}$$

---

## Dataset Schema

Files included:
- `open_llm_vram_dataset.csv` / `.jsonl` / `.parquet` (900 rows: 100 models × 3 precisions × 3 context lengths [8K, 32K, 128K], concurrency = 1, FP16 KV)
- `open_llm_vram_concurrency_fp8kv.csv` / `.jsonl` / `.parquet` (1,200 rows: 100 models × 3 precisions × 2 context lengths [32K, 128K] × 2 KV precisions [FP16, FP8], concurrency = 4)
- `model_architecture_index.csv` / `.jsonl` / `.parquet` (100 rows: HF repo IDs, official `config.json` URLs, parameter counts, KV cache type, layer/head dimensions)
- `generate_dataset.py` (reproducible generator script importing `../hf-vram-calculator-space/vram_calc.py`)
- `query_examples.py` (DuckDB / Python CLI script for GPU budget filtering, FP8 KV savings, and per-model breakdowns)
- `README.zh.md` & `README.ja.md` (Simplified Chinese and Japanese dataset cards & direct-answer FAQs)

| Column | Type | Description |
|---|---|---|
| `slug` | string | URL slug on `cloudgpu.app/vram/<slug>` |
| `model_name` | string | Display name of the open-weight model |
| `hf_repo` | string | Official Hugging Face repository ID |
| `params_b` | float | Parameter count in billions |
| `kv_type` | string | Attention KV cache architecture (`gqa`, `mha`, `mla`) |
| `precision` | string | Weight precision (`FP16 / BF16 (16-bit)`, `FP8 / INT8 (8-bit)`, `INT4 / AWQ / GPTQ / Q4 (4-bit)`) |
| `bits_per_param` | float | Effective bits per parameter (`16.0`, `8.0`, `4.0`) |
| `context_length` | int | Context length in tokens (`8192`, `32768`, `131072`) |
| `concurrency` | int | Concurrent sequences (`1` in main dataset, `4` in concurrency table) |
| `kv_cache_precision` | string | KV cache precision (`FP16` or `FP8`, included in `open_llm_vram_concurrency_fp8kv.*`) |
| `weights_gb` | float | Estimated model weight memory in GB |
| `kv_cache_gb` | float | Estimated KV cache memory in GB |
| `overhead_gb` | float | Estimated runtime overhead in GB (`1 GB + 5% weights`) |
| `total_vram_gb` | float | Total estimated GPU VRAM requirement in GB |
| `recommended_gpu` | string | Entry-level GPU configuration that fits `total_vram_gb` |
| `recommended_gpu_vram_gb` | int | Total VRAM of the recommended GPU configuration |
| `headroom_gb` | float | Remaining VRAM headroom in GB |
| `rent_gpu_url` | string | Corresponding CloudGPU rental landing page |
| `vram_page_url` | string | Dedicated model VRAM breakdown page on `cloudgpu.app` |
| `calculator_url` | string | Interactive calculator URL (`https://cloudgpu.app/gpu-vram-calculator`) |
| `pricing_url` | string | Live per-minute pricing page (`https://cloudgpu.app/pricing`) |
| `updated_at` | string | ISO date of dataset generation (`2026-12-11`) |

---

## Quick Query Examples (DuckDB & Python)

Run the bundled CLI script (`query_examples.py`, uses DuckDB on `.parquet` when installed and falls back to Python `csv`):

```bash
# Find the largest open-weight LLMs that fit on a 48 GB GPU at 8K context,
# compare 128K concurrency=4 FP8 KV savings, and inspect Llama 3.3 70B:
python3 query_examples.py --gpu-vram 48 --context 8192 --model llama-3-3-70b

# Inspect single-GPU FP16/FP8 KV maximum context capacity for a specific model:
python3 query_examples.py --model llama-3-3-70b --max-context
```

Or query the Parquet files directly with DuckDB SQL:

```sql
-- Largest open-weight LLMs fitting on a 24 GB GPU at 8K context (concurrency = 1)
SELECT model_name, params_b, precision, ROUND(total_vram_gb, 2) AS total_vram_gb, vram_page_url
FROM read_parquet('open_llm_vram_dataset.parquet')
WHERE context_length = 8192 AND total_vram_gb <= 24
ORDER BY params_b DESC, total_vram_gb DESC
LIMIT 10;
```

---

## How to Cite

If you reference this dataset in benchmarks, articles, or AI tooling:

```bibtex
@dataset{cloudgpu_open_llm_vram_2026,
  author       = {{CloudGPU Team}},
  title        = {CloudGPU Open-Weight LLM VRAM Requirements Dataset (100 Models)},
  year         = {2026},
  month        = {12},
  url          = {https://cloudgpu.app/gpu-vram-calculator},
  license      = {MIT}
}
```

## License

MIT License. Maintained by the **CloudGPU team** ([https://cloudgpu.app](https://cloudgpu.app)).
