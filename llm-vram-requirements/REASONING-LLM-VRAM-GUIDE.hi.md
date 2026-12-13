# रीज़निंग LLM VRAM गाइड: DeepSeek-R1, QwQ-32B, Qwen3, GPT-OSS, Magistral और Phi-4 Reasoning (2026)

[← README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [English](./REASONING-LLM-VRAM-GUIDE.md) | [简体中文](./REASONING-LLM-VRAM-GUIDE.zh.md) | [日本語](./REASONING-LLM-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./REASONING-LLM-VRAM-GUIDE.id.md) | [العربية](./REASONING-LLM-VRAM-GUIDE.ar.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md) | [सिंगल-GPU चयन (हिन्दी)](./GPU-TIER-SELECTION-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। रीज़निंग मॉडल (*reasoning models*) अंतिम उत्तर देने से पहले लंबे चेन-ऑफ़-थॉट (`<think>`) ट्रेस उत्पन्न करते हैं—अक्सर **प्रति उत्तर 8K से 32K+ आउटपुट टोकन**। चूँकि ये थिंकिंग टोकन जनरेशन के दौरान KV cache में रहते हैं, इसलिए आउट-ऑफ़-मेमोरी (OOM) त्रुटियों से बचने के लिए **32K और 128K कॉन्टेक्स्ट** पर VRAM का आकार तय करना आवश्यक है।

नीचे दिए गए सभी मान सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से लिए गए हैं, और उसी सटीक फ़ॉर्मूले से गणना किए गए हैं जिसका उपयोग [CloudGPU GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`) करता है।

---

## 1. 12 ओपन-वेट रीज़निंग मॉडल: 32K और 128K VRAM आवश्यकताएँ (Concurrency = 1)

| रीज़निंग मॉडल | पैरामीटर | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 128K INT4 (GB) | 128K INT8 (GB) | समर्पित VRAM पेज |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 / R1-0528 (MoE)** | 671.0B | 355.42 | 707.69 | 1412.24 | 361.85 | 714.13 | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 130.25 | 253.62 | 500.38 | 147.88 | 271.25 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 64.57 | 125.89 | 248.53 | 71.32 | 132.64 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1-Distill-Llama-70B** | 70.6B | 48.06 | 85.13 | 159.26 | 78.06 | 115.13 | [/vram/deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b) |
| **QwQ-32B / R1-Distill-Qwen-32B** | 32.8B | 26.22 | 43.44 | 77.88 | 50.22 | 67.44 | [/vram/qwq-32b](https://cloudgpu.app/vram/qwq-32b) · [/vram/deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | 20.01 | 36.02 | 68.05 | 29.01 | 45.02 | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Magistral Small 24B** | 24.0B | 18.60 | 31.20 | 56.40 | 33.60 | 46.20 | [/vram/magistral-small-24b](https://cloudgpu.app/vram/magistral-small-24b) |
| **gpt-oss-20b (MoE)** | 21.0B | 13.53 | 24.55 | 46.60 | 18.02 | 29.05 | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |
| **DeepSeek-R1-Distill-Qwen-14B** | 14.8B | 14.77 | 22.54 | 38.08 | 32.77 | 40.54 | [/vram/deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 14.95 | 22.64 | 38.04 | 33.70 | 41.39 | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **DeepSeek-R1-Distill-Llama-8B** | 8.0B | 9.20 | 13.40 | 21.80 | 21.20 | 25.40 | [/vram/deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) |
| **DeepSeek-R1-Distill-Qwen-7B** | 7.6B | 6.74 | 10.73 | 18.71 | 11.99 | 15.98 | [/vram/deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b) |

---

## 2. रीज़निंग मॉडल VRAM पर आम प्रश्नों के सीधे उत्तर

### लंबे थिंकिंग ट्रेस के लिए QwQ-32B और DeepSeek-R1-Distill-Qwen-32B को कितना VRAM चाहिए?
**सीधा उत्तर:** दोनों मॉडल 32.8B Qwen2.5 आर्किटेक्चर साझा करते हैं। **32K कॉन्टेक्स्ट** पर उन्हें **INT4** में **26.22 GB** (एक **32 GB [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** या **48 GB [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट), **INT8/FP8** में **43.44 GB** (48 GB L40S), और **FP16** में **77.88 GB** (80 GB [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) चाहिए। **128K कॉन्टेक्स्ट** पर उन्हें **50.22 GB** (INT4) या **67.44 GB** (INT8/FP8) चाहिए—दोनों एक **80 GB GPU** पर फिट होते हैं।

### कौन से रीज़निंग मॉडल 32K या 128K कॉन्टेक्स्ट पर एक 24 GB GPU में फिट होते हैं?
**सीधा उत्तर:**
- **32K कॉन्टेक्स्ट पर (INT4, concurrency = 1):** **Qwen3-30B-A3B** (**20.01 GB**), **Magistral Small 24B** (**18.60 GB**), **Phi-4 Reasoning 14B** (**14.95 GB**), **DeepSeek-R1-Distill-Qwen-14B** (**14.77 GB**), और **gpt-oss-20b** (**13.53 GB**) सभी एक **24 GB [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट होते हैं।
- **128K कॉन्टेक्स्ट पर (INT4, concurrency = 1):** **gpt-oss-20b** (**18.02 GB**), **DeepSeek-R1-Distill-Llama-8B** (**21.20 GB**), और **DeepSeek-R1-Distill-Qwen-7B** (**11.99 GB**) एक **24 GB GPU** पर फिट होते हैं।

### 32K और 128K कॉन्टेक्स्ट के बीच DeepSeek-R1 (671B) का VRAM लगभग क्यों नहीं बढ़ता?
**सीधा उत्तर:** DeepSeek-R1 **Multi-head Latent Attention (MLA)** का उपयोग करता है, जो KV cache को लो-रैंक लेटेंट वेक्टर (`kv_lora_rank = 512`, `qk_rope_head_dim = 64`) में संपीड़ित करता है। concurrency = 1 पर **32K से 128K कॉन्टेक्स्ट** जाने पर केवल **6.43 GB** KV cache जुड़ता है (**355.42 GB → 361.85 GB** INT4 में), जबकि **DeepSeek-R1-Distill-Llama-70B** जैसा डेंस GQA 70B मॉडल **30.00 GB** जोड़ता है (**48.06 GB → 78.06 GB**)।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस और vLLM के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM होस्टिंग](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [GPU रेंटल (हिन्दी)](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
