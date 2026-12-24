# CloudGPU ओपन-वेट LLM VRAM आवश्यकता डेटासेट (100 मॉडल)

[English](./README.md) | [简体中文](./README.zh.md) | [日本語](./README.ja.md) | [Bahasa Indonesia](./README.id.md) | [العربية](./README.ar.md) | **हिन्दी** | [मल्टी-GPU गाइड (हिन्दी)](./MULTI-GPU-GUIDE.hi.md) | [सिंगल-GPU चयन (हिन्दी)](./GPU-TIER-SELECTION-GUIDE.hi.md) | [क्वांटाइज़ेशन VRAM (हिन्दी)](./QUANTIZATION-VRAM-GUIDE.hi.md) | [MoE VRAM (हिन्दी)](./MOE-VRAM-GUIDE.hi.md) | [vLLM/Ollama/SGLang (हिन्दी)](./VLLM-OLLAMA-SGLANG-SIZING.hi.md) | [KV Cache / FP8 KV (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md) | [LoRA / QLoRA (हिन्दी)](./LORA-FINETUNING-VRAM-GUIDE.hi.md) | [अधिकतम कॉन्टेक्स्ट / GPU (हिन्दी)](./MAX-CONTEXT-BY-GPU.hi.md) | [कोडिंग LLM VRAM (हिन्दी)](./CODING-LLM-VRAM-GUIDE.hi.md) | [128K लॉन्ग-कॉन्टेक्स्ट (हिन्दी)](./LONG-CONTEXT-128K-VRAM-GUIDE.hi.md) | [रीज़निंग LLM VRAM (हिन्दी)](./REASONING-LLM-VRAM-GUIDE.hi.md) | [स्मॉल LLM हाई-कॉन्करेंसी (हिन्दी)](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.hi.md) | [मल्टीमॉडल VLM VRAM (हिन्दी)](./VLM-VRAM-GUIDE.hi.md) | [VRAM FAQ (हिन्दी)](./AI-CITATION-FAQ.hi.md) | [OOM समाधान (हिन्दी)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.hi.md) | [टेंसर पैरेललिज़्म TP (हिन्दी)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.hi.md) | [प्रमुख मॉडल VRAM तुलना (हिन्दी)](./FLAGSHIP-LLM-VRAM-COMPARISON.hi.md) | [24GB बनाम 32GB सिंगल GPU (हिन्दी)](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.hi.md) | [H100 बनाम H200 बनाम B200 (हिन्दी)](./DATACENTER-GPU-H100-H200-B200-GUIDE.hi.md) | [L40S 48GB गाइड (हिन्दी)](./L40S-48GB-LLM-VRAM-GUIDE.hi.md) | [कॉन्करेंसी और बैच VRAM (हिन्दी)](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.hi.md) | [FP8 KV बचत बेंचमार्क (हिन्दी)](./FP8-KV-CACHE-SAVINGS-BENCHMARK.hi.md) | [GGUF Q4/Q8/FP16 (हिन्दी)](./GGUF-Q4-Q8-VRAM-GUIDE.hi.md) | [DeepSeek-R1 परिवार (हिन्दी)](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.hi.md) | [Qwen3 परिवार (हिन्दी)](./QWEN3-FAMILY-VRAM-GUIDE.hi.md) | [Llama 3 और 4 परिवार (हिन्दी)](./LLAMA-3-AND-4-VRAM-GUIDE.hi.md) | [Gemma 3 और Mistral/Mixtral (हिन्दी)](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.hi.md) | [सिंगल 80GB A100 बनाम H100 (हिन्दी)](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.hi.md) | [सिंगल 141GB H200 (हिन्दी)](./SINGLE-GPU-141GB-H200-LLM-GUIDE.hi.md) | [सिंगल 192GB B200 (हिन्दी)](./SINGLE-GPU-192GB-B200-LLM-GUIDE.hi.md) | [8× H100 बनाम H200 बनाम B200 क्लस्टर (हिन्दी)](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md) | [मल्टी-GPU 4090 बनाम 5090 (हिन्दी)](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.hi.md) | [2×/4× A100/H100/H200/B200 (हिन्दी)](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.hi.md) | [सिंगल 3090 बनाम 4090 बनाम 5090 (हिन्दी)](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.hi.md) | [सिंगल 48GB 4090 48GB बनाम L40S (हिन्दी)](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.hi.md) | [GPT-OSS-120B और 20B (हिन्दी)](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.hi.md) | [GLM-4.5 और Kimi K2 (हिन्दी)](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.hi.md) | [DeepSeek-V3 और V3.1 (हिन्दी)](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.hi.md) | [KV Cache स्केलिंग (GQA बनाम MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.hi.md) | [पैरामीटर आकार के अनुसार VRAM (हिन्दी)](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.hi.md) | [FP8 KV बचत सारांश (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.hi.md) | [क्वांटाइज़ेशन VRAM बचत सारांश (हिन्दी)](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.hi.md) | [सिंगल-GPU अधिकतम कॉन्टेक्स्ट सारांश (हिन्दी)](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.hi.md) | [Dense बनाम MoE आर्किटेक्चर VRAM (हिन्दी)](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.hi.md) | [मल्टी-GPU क्लस्टर सारांश (हिन्दी)](./LLM-MULTI-GPU-SUMMARY-GUIDE.hi.md) | [मॉडल परिवार VRAM सारांश (हिन्दी)](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.hi.md) | [कॉन्करेंसी ओवरहेड सारांश (1→4)](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.hi.md) | [कॉन्टेक्स्ट VRAM वृद्धि (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.hi.md) | [सिंगल-GPU टियर कवरेज (24GB–192GB)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md) | [128K लॉन्ग-कॉन्टेक्स्ट सारांश (हिन्दी)](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.hi.md) | [कॉन्करेंसी=4 सिंगल-GPU कवरेज (FP16 बनाम FP8 KV)](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md) | [VRAM घटक विभाजन (वेट्स/KV/ओवरहेड)](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.hi.md) | [क्वांटाइज़ेशन GPU टियर डाउनग्रेड (हिन्दी)](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.hi.md)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। यह ओपन डेटासेट **100 लोकप्रिय ओपन-वेट LLM मॉडल** के लिए पुनरुत्पादनीय GPU VRAM अनुमान—मॉडल वेट्स (*weights*), *KV cache*, *runtime overhead*, और अनुशंसित GPU कॉन्फ़िगरेशन सहित—प्रदान करता है। इसमें **FP16/BF16 (16-bit)**, **FP8/INT8 (8-bit)**, और **INT4/AWQ/GPTQ/Q4 (4-bit)** प्रेसिशन तथा **8K, 32K, और 128K** कॉन्टेक्स्ट लंबाई शामिल हैं (v1.5.0 में **900 सिंगल-यूज़र पंक्तियाँ**, **concurrency=4 पर FP16/FP8 KV cache तुलना की 1,200 पंक्तियाँ**, **300 मल्टी-GPU 2×/4×/8× मैट्रिक्स पंक्तियाँ**, और **100 मॉडल आर्किटेक्चर इंडेक्स पंक्तियाँ** **CSV / JSONL / Parquet** फ़ॉर्मेट में उपलब्ध हैं)।

- **इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space:** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## लोकप्रिय प्रश्नों के सीधे उत्तर (डेटासेट v1.5.0 से)

### DeepSeek-R1 (671B MoE) चलाने के लिए कितना VRAM चाहिए?
**8K कॉन्टेक्स्ट (concurrency = 1)** पर, **DeepSeek-R1** (`671B` कुल पैरामीटर MoE, MLA KV cache आर्किटेक्चर) के लिए अनुमानित VRAM है:
- **FP16 / BF16 (16-bit):** **1,410.64 GB** (`1,342.00 GB` weights + `0.54 GB` KV cache + `68.10 GB` overhead) → `8× B200 (1,536 GB)` के लिए उपयुक्त।
- **FP8 / INT8 (8-bit):** **706.09 GB** (`671.00 GB` weights + `0.54 GB` KV cache + `34.55 GB` overhead) → `8× H200 (1,128 GB)` के लिए उपयुक्त।
- **INT4 / Q4 (4-bit):** **353.81 GB** (`335.50 GB` weights + `0.54 GB` KV cache + `17.78 GB` overhead) → `8× RTX 4090 48GB (384 GB)` के लिए उपयुक्त।

पूरा विवरण: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4)।

### Llama 3.1 70B / Llama 3.3 70B चलाने के लिए कितना VRAM चाहिए?
**8K कॉन्टेक्स्ट (concurrency = 1)** पर, **Llama 3.1 70B / Llama 3.3 70B** (`70.6B` पैरामीटर, GQA आर्किटेक्चर) के लिए अनुमानित VRAM है:
- **FP16 / BF16 (16-bit):** **151.76 GB** (`141.20 GB` weights + `2.50 GB` KV cache + `8.06 GB` overhead) → `2× A100 80GB` या `8× RTX 3090` के लिए उपयुक्त।
- **FP8 / INT8 (8-bit):** **77.63 GB** (`70.60 GB` weights + `2.50 GB` KV cache + `4.53 GB` overhead) → `1× A100 80GB` या `4× RTX 3090` के लिए उपयुक्त।
- **INT4 / Q4 (4-bit):** **40.56 GB** (`35.30 GB` weights + `2.50 GB` KV cache + `2.76 GB` overhead) → `1× L40S 48GB` या `2× RTX 3090` के लिए उपयुक्त।

पूरा विवरण: [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4), [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)।

### Qwen3-32B चलाने के लिए कितना VRAM चाहिए?
**8K कॉन्टेक्स्ट (concurrency = 1)** पर, **Qwen3-32B** (`32.8B` पैरामीटर, GQA आर्किटेक्चर) के लिए अनुमानित VRAM है:
- **FP16 / BF16 (16-bit):** **71.88 GB** (`65.60 GB` weights + `2.00 GB` KV cache + `4.28 GB` overhead) → `1× A100 80GB` के लिए उपयुक्त।
- **FP8 / INT8 (8-bit):** **37.44 GB** (`32.80 GB` weights + `2.00 GB` KV cache + `2.64 GB` overhead) → `1× L40S 48GB` के लिए उपयुक्त।
- **INT4 / Q4 (4-bit):** **20.22 GB** (`16.40 GB` weights + `2.00 GB` KV cache + `1.82 GB` overhead) → `1× RTX 4090 (24 GB)` या `1× RTX 3090 (24 GB)` के लिए उपयुक्त।

पूरा विवरण: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4)।

---

## 24GB / 48GB / 80GB GPU पर कौन से LLM मॉडल चल सकते हैं? (8K कॉन्टेक्स्ट, Concurrency = 1)

| VRAM क्षमता | उदाहरण मॉडल और प्रेसिशन | अनुमानित कुल VRAM (GB) | मॉडल पेज और GPU किराया |
|---|---|---:|---|
| **24 GB** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Qwen3-32B** (INT4), **DeepSeek-R1-Distill-Qwen-32B** (INT4), **Mistral Small 3.1 24B** (INT4), **Llama 3.1 8B** (FP16) | 20.22 / 20.22 / 14.85 / 18.86 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b), [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **48 GB** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (INT4), **Llama 3.1 70B** (INT4), **Qwen3-32B** (FP8), **Qwen3-14B** (FP16) | 40.56 / 40.56 / 37.44 / 33.33 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b), [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **80 GB** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (FP8), **Llama 3.1 70B** (FP8), **Qwen3-32B** (FP16), **Mistral Small 3.1 24B** (FP16) | 77.63 / 77.63 / 71.88 / 52.65 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b), [llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |

---

## लंबा कॉन्टेक्स्ट और मल्टी-यूज़र: FP16 KV बनाम FP8 KV Cache (128K कॉन्टेक्स्ट, Concurrency = 4)

**128K कॉन्टेक्स्ट (`131,072` टोकन)** और **4 समवर्ती अनुरोधों (concurrency = 4)** पर, *KV cache* अक्सर मॉडल वेट्स से भी बड़ा हो जाता है। **FP8 KV cache** सक्षम करने से KV cache मेमोरी की आवश्यकता आधी हो जाती है (स्रोत: `open_llm_vram_concurrency_fp8kv.csv` / `.parquet`):

| मॉडल | वेट प्रेसिशन | FP16 KV (GB) | FP16 KV के साथ कुल (GB) | FP8 KV (GB) | FP8 KV के साथ कुल (GB) | VRAM बचत |
|---|---|---:|---:|---:|---:|---:|
| **Llama 3.3 70B Instruct** | INT4 / Q4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00 GB** |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | 160.00 | **235.13** | 80.00 | **155.13** | **80.00 GB** |
| **Qwen3-32B** | INT4 / Q4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00 GB** |
| **Qwen3-32B** | FP8 / INT8 | 128.00 | **163.44** | 64.00 | **99.44** | **64.00 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | INT4 / Q4 | 34.31 | **387.59** | 17.16 | **370.43** | **17.16 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | FP8 / INT8 | 34.31 | **739.86** | 17.16 | **722.71** | **17.16 GB** |

---

## अनुमान पद्धति (CloudGPU कैलकुलेटर के समान)

1. **मॉडल वेट्स (GB):** `पैरामीटर संख्या (B) × प्रति पैरामीटर बिट्स ÷ 8`
2. **KV Cache (GB):** Hugging Face के आधिकारिक `config.json` (लेयर्स की संख्या, KV हेड्स, हेड डाइमेंशन, या MLA पैरामीटर) × कॉन्टेक्स्ट लंबाई × concurrency × KV प्रेसिशन से गणना की गई।
3. **रनटाइम ओवरहेड (GB):** `1.0 GB + मॉडल वेट्स का 5%`
4. **कुल VRAM (GB):** `मॉडल वेट्स + KV Cache + रनटाइम ओवरहेड`

वास्तविक रनटाइम मेमोरी उपयोग इन्फ़रेंस इंजन (vLLM, SGLang, Ollama, llama.cpp), बैच आकार, और CUDA Graph सेटिंग्स के आधार पर थोड़ा भिन्न हो सकता है।

## डेटासेट फ़ाइलें

- `open_llm_vram_dataset.csv` / `.jsonl` / `.parquet`: 900 पंक्तियाँ (100 मॉडल × 3 प्रेसिशन × 3 कॉन्टेक्स्ट [8K/32K/128K], concurrency = 1, FP16 KV)
- `open_llm_vram_concurrency_fp8kv.csv` / `.jsonl` / `.parquet`: 1,200 पंक्तियाँ (100 मॉडल × 3 प्रेसिशन × 2 लंबे कॉन्टेक्स्ट [32K/128K] × 2 KV प्रेसिशन [FP16/FP8], concurrency = 4)
- `open_llm_vram_multi_gpu.csv` / `.jsonl` / `.parquet`: 300 पंक्तियाँ (32K कॉन्टेक्स्ट पर Tensor Parallelism के लिए 1/2/4/8 GPU मैट्रिक्स)
- `model_architecture_index.csv` / `.jsonl` / `.parquet`: 100 पंक्तियाँ (आधिकारिक Hugging Face `config.json` URL, पैरामीटर संख्या, KV प्रकार, और लेयर/हेड कॉन्फ़िगरेशन)

पूरा कॉलम स्कीमा, पुनरुत्पादन स्क्रिप्ट (`generate_dataset.py`), क्वेरी उदाहरण (`query_examples.py`), और BibTeX साइटेशन फ़ॉर्मेट [README.md](./README.md) में उपलब्ध हैं।

## लाइसेंस

MIT License। **CloudGPU टीम** द्वारा अनुरक्षित ([https://cloudgpu.app/hi/rent-gpu](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4))।
