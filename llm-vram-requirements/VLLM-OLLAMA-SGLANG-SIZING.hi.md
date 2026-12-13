# vLLM, Ollama और SGLang VRAM साइज़िंग व OOM ट्रबलशूटिंग गाइड (2026)

[← हिन्दी डेटासेट कार्ड पर वापस जाएँ](./README.hi.md) | [English Version](./VLLM-OLLAMA-SGLANG-SIZING.md) | [इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। नीचे दिए गए सभी बेसलाइन VRAM आँकड़े सीधे ओपन डेटासेट `open_llm_vram_dataset.csv` और `open_llm_vram_concurrency_fp8kv.csv` से लिए गए हैं और [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) के समान फ़ॉर्मूले पर आधारित हैं।

---

## 1. vLLM, SGLang और Ollama में VRAM आवंटन का अंतर

| इंफरेंस इंजन | डिफ़ॉल्ट VRAM व्यवहार | प्रमुख मेमोरी नियंत्रण फ़्लैग | सामान्य हेडरूम अभ्यास |
|---|---|---|---|
| **vLLM** | स्टार्टअप पर PagedAttention KV Cache पूल के लिए कुल VRAM का निश्चित हिस्सा आरक्षित करता है (डिफ़ॉल्ट `0.90`)। | `--gpu-memory-utilization`, `--max-model-len`, `--max-num-seqs`, `--kv-cache-dtype fp8`, `--enforce-eager` | CUDA graph OOM पर `--gpu-memory-utilization` को `0.85` करें और `--max-model-len` सीमित रखें। |
| **SGLang** | RadixAttention KV Cache के लिए खाली VRAM का स्थिर हिस्सा आरक्षित करता है (डिफ़ॉल्ट `~0.88–0.90`)। | `--mem-fraction-static`, `--context-length`, `--kv-cache-dtype fp8_e5m2`, `--disable-cuda-graph` | लंबे कॉन्टेक्स्ट या उच्च कॉन्करेंसी के लिए `--mem-fraction-static` को `0.80–0.85` करें। |
| **Ollama (llama.cpp)** | `num_ctx` और `OLLAMA_NUM_PARALLEL` के आधार पर वेट्स + KV Cache गतिशील रूप से आवंटित करता है। | `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0` | 24 GB / 48 GB GPU पर `num_ctx` को `32K`/`128K` बढ़ाने पर साइलेंट CPU ऑफ़लोडिंग से सावधान रहें। |

---

## 2. संदर्भ VRAM बजट (Concurrency = 1, FP16 KV Cache)

| मॉडल | प्रेसिशन | 8K कुल (GB) | 32K कुल (GB) | 128K कुल (GB) | मॉडल VRAM पेज |
|---|---|---:|---:|---:|---|
| **Llama 3.1 8B** | FP16 / BF16 | **18.86** | **21.86** | **33.86** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B** | INT4 / Q4 | **6.22** | **9.22** | **21.22** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-14B** | FP8 / INT8 | **17.79** | **21.54** | **36.54** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-14B** | INT4 / Q4 | **10.02** | **13.77** | **28.77** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-32B** | FP16 / BF16 | **71.88** | **77.88** | **101.88** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **67.44** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **20.22** | **26.22** | **50.22** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | FP8 / INT8 | **77.63** | **85.13** | **115.13** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | **48.06** | **78.06** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **706.09** | **707.69** | **714.13** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **353.81** | **355.42** | **361.85** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |

---

## 3. सामान्य OOM परिदृश्यों के सीधे उत्तर

### 24 GB GPU पर Qwen3-32B INT4 के साथ vLLM स्टार्टअप पर OOM क्यों होता है?
**8K** पर Qwen3-32B INT4 को **20.22 GB** चाहिए (24 GB RTX 4090 में फ़िट), लेकिन `--max-model-len 8192` के बिना vLLM 32K कॉन्टेक्स्ट (**26.22 GB**) आरक्षित करता है और स्टार्टअप पर OOM हो जाता है।

### Llama 3.3 70B INT4 सिंगल 48 GB L40S पर 8K में चलता है लेकिन 32K में विफल क्यों होता है?
**8K** पर **40.56 GB** चाहिए, जबकि **32K** पर KV Cache 10.00 GB होकर कुल **48.06 GB** हो जाता है। समाधान: `--max-model-len 16384` सेट करें, FP8 KV (`--kv-cache-dtype fp8`) सक्षम करें, या 80 GB GPU (A100 80GB / H100) का उपयोग करें।

### `num_ctx` बढ़ाने पर Ollama अचानक धीमा क्यों हो जाता है?
VRAM भरने पर Ollama क्रैश होने के बजाय कुछ लेयर्स को RAM/CPU पर ऑफ़लोड कर देता है। `OLLAMA_FLASH_ATTENTION=1` और `OLLAMA_KV_CACHE_TYPE=q8_0` सक्षम करें।

---

## 4. CloudGPU पर vLLM या Ollama डिप्लॉय करें

CloudGPU **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** प्रदान करता है। नवीनतम मूल्य [/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और रियल-टाइम GPU उपलब्धता [/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें:
- [vLLM टेम्पलेट](https://cloudgpu.app/templates/vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Ollama टेम्पलेट](https://cloudgpu.app/templates/ollama?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*रखरखाव: **CloudGPU टीम** (`https://cloudgpu.app`)।*
