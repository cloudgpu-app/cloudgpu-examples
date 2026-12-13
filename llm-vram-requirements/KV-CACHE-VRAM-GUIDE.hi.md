# KV Cache VRAM गणना और FP8 KV बचत गाइड: GQA बनाम MLA तुलना (2026)

[← हिन्दी डेटासेट कार्ड पर वापस जाएँ](./README.hi.md) | [English Version](./KV-CACHE-VRAM-GUIDE.md) | [इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। लंबे कॉन्टेक्स्ट (32K–128K) या उच्च कॉन्करेंसी पर, **KV Cache** अक्सर मॉडल वेट्स से पहले ही VRAM की मुख्य सीमा बन जाता है।

नीचे दिए गए सभी आँकड़े सीधे **100 ओपन-वेट LLM डेटासेट** (`open_llm_vram_concurrency_fp8kv.csv` और `model_architecture_index.csv`) से लिए गए हैं और [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) के समान फ़ॉर्मूले पर आधारित हैं।

---

## 1. KV Cache फ़ॉर्मूला: GQA (93 मॉडल) बनाम MLA (7 मॉडल)

- **GQA:** `KV Cache (bytes) = 2 × Layers × KV_Heads × Head_Dim × Context × Concurrency × Bytes_per_Element`
- **MLA:** `KV Cache (bytes) = Layers × (kv_lora_rank + qk_rope_head_dim) × Context × Concurrency × Bytes_per_Element`
- **KV प्रेसिशन:** `FP16/BF16 KV` = **2 बाइट**; `FP8 KV` (vLLM/SGLang में `--kv-cache-dtype fp8`) = **1 बाइट** (KV Cache VRAM को **50%** कम करता है)।

---

## 2. 10 लोकप्रिय मॉडलों के लिए FP16 KV बनाम FP8 KV तुलना (INT4 वेट्स, Concurrency = 4)

| मॉडल | KV आर्किटेक्चर | कॉन्टेक्स्ट | वेट्स (GB) | FP16 KV (GB) | FP8 KV (GB) | FP8 बचत (GB) | कुल (FP16 KV) | कुल (FP8 KV) | मॉडल VRAM पेज |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemma 3 27B IT** | GQA (62L, 16 KV) | 32K | 13.70 | 62.00 | 31.00 | **31.00** | 77.39 GB | **46.39 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Gemma 3 27B IT** | GQA (62L, 16 KV) | 128K | 13.70 | 248.00 | 124.00 | **124.00** | 263.38 GB | **139.38 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KV) | 32K | 35.30 | 40.00 | 20.00 | **20.00** | 78.06 GB | **58.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KV) | 128K | 35.30 | 160.00 | 80.00 | **80.00** | 198.06 GB | **118.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | GQA (64L, 8 KV) | 32K | 16.40 | 32.00 | 16.00 | **16.00** | 50.22 GB | **34.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | GQA (64L, 8 KV) | 128K | 16.40 | 128.00 | 64.00 | **64.00** | 146.22 GB | **82.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94L, 4 KV) | 32K | 117.50 | 23.50 | 11.75 | **11.75** | 147.88 GB | **136.12 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | GQA (40L, 8 KV) | 32K | 12.00 | 20.00 | 10.00 | **10.00** | 33.60 GB | **23.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Llama 3.1 8B Instruct** | GQA (32L, 8 KV) | 32K | 4.01 | 16.00 | 8.00 | **8.00** | 21.22 GB | **13.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48L, 4 KV) | 32K | 15.25 | 12.00 | 6.00 | **6.00** | 29.01 GB | **23.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | GQA (36L, 8 KV, hd=64) | 32K | 58.40 | 9.00 | 4.50 | **4.50** | 71.32 GB | **66.82 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | MLA (61L, 512+64) | 128K | 335.50 | 34.31 | 17.16 | **17.15** | 387.59 GB | **370.43 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Kimi K2 (1T MoE)** | MLA (61L, 512+64) | 128K | 500.00 | 34.31 | 17.16 | **17.15** | 560.31 GB | **543.16 GB** | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |

---

## 3. KV Cache प्रश्नों के सीधे उत्तर

### DeepSeek-R1 (671B) का KV Cache Llama 3.3 (70B) से छोटा क्यों है?
DeepSeek-R1 **MLA** का उपयोग करता है, इसलिए 128K और concurrency=4 पर इसका FP16 KV Cache केवल **34.31 GB** (FP8 KV **17.16 GB**) है, जबकि Llama 3.3 70B GQA को **160.00 GB** चाहिए।

### FP8 KV Cache कब GPU टियर को एक स्तर नीचे लाता है?
- **Mistral Small 3.1 24B (INT4, 32K, c=4):** **33.60 GB** से घटकर **23.60 GB** → सिंगल **24 GB [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** में फ़िट।
- **Gemma 3 27B IT (INT4, 32K, c=4):** **77.39 GB** से घटकर **46.39 GB** → सिंगल **48 GB [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** में फ़िट।

---

## 4. CloudGPU पर मूल्य और उपलब्धता

CloudGPU **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** प्रदान करता है। नवीनतम मूल्य [/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और रियल-टाइम GPU उपलब्धता [/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें।

*रखरखाव: **CloudGPU टीम** (`https://cloudgpu.app`)।*
