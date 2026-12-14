# Ollama और llama.cpp के लिए GGUF Q4 बनाम Q8 बनाम FP16 VRAM गाइड (2026)

[← हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [क्वांटाइज़ेशन VRAM गाइड](./QUANTIZATION-VRAM-GUIDE.hi.md) | [vLLM / Ollama / SGLang चयन](./VLLM-OLLAMA-SGLANG-SIZING.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **Ollama** और **llama.cpp** में **Q4** (4-bit GGUF, जैसे `Q4_K_M`) FP16 की तुलना में मॉडल वेट्स की VRAM को लगभग 75% कम कर देता है, जबकि **Q8** (8-bit GGUF, `Q8_0`) लगभग 50% VRAM बचाते हुए FP16 के बहुत करीब गुणवत्ता बनाए रखता है। नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) से लिए गए हैं।

---

## 1. Q4 बनाम Q8 बनाम FP16 VRAM आवश्यकताएँ (8K और 32K कॉन्टेक्स्ट)

| मॉडल | Q4 (4-bit) 8K (GB) | Q4 (4-bit) 32K (GB) | Q8 (8-bit) 8K (GB) | Q8 (8-bit) 32K (GB) | FP16 8K (GB) | अनुशंसित 1× GPU (Q4 / Q8) | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), Q4 8K) / 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), Q8 8K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Ollama और llama.cpp के लिए व्यावहारिक साइज़िंग नोट्स

- **Ollama में `num_ctx` पर ध्यान दें:** कॉन्टेक्स्ट को 8K से 32K करने पर Q4 में **Gemma 3 27B** के लिए **+11.62 GB** (`19.26 → 30.88 GB`) और **Qwen3-32B** के लिए **+6.00 GB** (`20.22 → 26.22 GB`) अतिरिक्त मेमोरी लगती है, जिससे दोनों 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) से 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) श्रेणी में चले जाते हैं।
- **सीमा के करीब होने पर KV cache क्वांटाइज़ेशन चालू करें:** `OLLAMA_KV_CACHE_TYPE=q8_0` (या `llama-server` में `-ctk q8_0 -ctv q8_0`) सेट करने से KV cache मेमोरी आधी हो जाती है, जिससे **Llama 3.3 70B Q4 32K** आराम से सिंगल **48 GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))** में आ जाता है।

---

## 3. कोई भी मॉडल जाँचें और डिप्लॉय करें

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
