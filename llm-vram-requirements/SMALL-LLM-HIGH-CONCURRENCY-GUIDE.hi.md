# 24 GB और 32 GB GPU के लिए स्मॉल LLM (1B–14B) हाई-कॉन्करेंसी VRAM गाइड (2026)

[← README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [English](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md) | [简体中文](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.zh.md) | [日本語](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ja.md) | [Bahasa Indonesia](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.id.md) | [العربية](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ar.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md) | [सिंगल-GPU चयन (हिन्दी)](./GPU-TIER-SELECTION-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। छोटे ओपन-वेट LLM (1B–14B पैरामीटर) के वेट्स बहुत कम जगह लेते हैं (INT4 में 0.5–7.4 GB), जिसके कारण **समवर्ती लॉन्ग-कॉन्टेक्स्ट सर्विंग** के दौरान उनके GPU VRAM को कम आँकना आसान हो जाता है। **4 समवर्ती उपयोगकर्ताओं के साथ 32K–128K कॉन्टेक्स्ट** पर KV cache मॉडल वेट्स से **5× से 30×** तक अधिक हो सकता है।

नीचे दिए गए सभी मान सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_concurrency_fp8kv.csv`) से लिए गए हैं, और उसी सटीक फ़ॉर्मूले से गणना किए गए हैं जिसका उपयोग [CloudGPU GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`) करता है।

---

## 1. Concurrency = 4 पर 10 स्मॉल LLM (1B–14B) (INT4 वेट्स, FP16 बनाम FP8 KV)

| स्मॉल LLM | पैरामीटर | INT4 वेट्स (GB) | कुल 32K FP16 KV | कुल 32K FP8 KV | कुल 128K FP16 KV | कुल 128K FP8 KV | समर्पित VRAM पेज |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-14B** | 14.8B | 7.40 | 28.77 GB | **18.77 GB** | 88.77 GB | 48.77 GB | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 7.33 | 33.70 GB | **21.20 GB** | 108.70 GB | 58.70 GB | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **Gemma 3 12B** | 12.2B | 6.10 | 55.41 GB | 31.41 GB | 199.41 GB | 103.41 GB | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen3-8B** | 8.2B | 4.10 | **23.30 GB** | **14.30 GB** | 77.30 GB | 41.30 GB | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Llama 3.1 8B Instruct** | 8.03B | 4.01 | **21.22 GB** | **13.22 GB** | 69.22 GB | 37.22 GB | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen 2.5 7B Instruct** | 7.6B | 3.80 | **11.99 GB** | **8.49 GB** | 32.99 GB | **18.99 GB** | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |
| **Gemma 3 4B** | 4.3B | 2.15 | **20.26 GB** | **11.76 GB** | 71.26 GB | 37.26 GB | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |
| **Qwen3-4B** | 4.0B | 2.00 | **21.10 GB** | **12.10 GB** | 75.10 GB | 39.10 GB | [/vram/qwen3-4b](https://cloudgpu.app/vram/qwen3-4b) |
| **Llama 3.2 3B Instruct** | 3.21B | 1.60 | **16.69 GB** | **9.69 GB** | 58.69 GB | 30.69 GB | [/vram/llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b) |
| **Gemma 3 1B Instruct** | 1.0B | 0.50 | **4.78 GB** | **3.15 GB** | **14.53 GB** | **8.03 GB** | [/vram/gemma-3-1b](https://cloudgpu.app/vram/gemma-3-1b) |

*बोल्ड मान एक **24 GB GPU** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर फिट होते हैं।*

---

## 2. स्मॉल-LLM कॉन्करेंसी पर आम प्रश्नों के सीधे उत्तर

### क्या एक 24 GB GPU (RTX 4090) 32K कॉन्टेक्स्ट पर Qwen3-14B या Phi-4 Reasoning के लिए 4 समवर्ती उपयोगकर्ताओं को सेवा दे सकता है?
**सीधा उत्तर:** हाँ—**FP8 KV cache** सक्षम करने (`--kv-cache-dtype fp8` vLLM / SGLang में) और **INT4 वेट्स** के साथ:
- **Qwen3-14B (32K, concurrency = 4):** **28.77 GB** (FP16 KV) से घटकर **18.77 GB** (FP8 KV) हो जाता है, जो एक **24 GB [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर आराम से फिट होता है।
- **Phi-4 Reasoning 14B (32K, concurrency = 4):** **33.70 GB** (FP16 KV) से घटकर **21.20 GB** (FP8 KV) हो जाता है, और एक **24 GB GPU** पर फिट होता है।

### कौन सा 7B–8B मॉडल एक 24 GB GPU पर 4 समवर्ती उपयोगकर्ताओं के साथ 128K कॉन्टेक्स्ट संभाल सकता है?
**सीधा उत्तर:** **Qwen 2.5 7B Instruct** (INT4 वेट्स + FP8 KV) को **4 समवर्ती 128K सत्रों** के लिए केवल **18.99 GB** कुल VRAM चाहिए—जो एक **24 GB GPU** पर फिट होता है। इसके विपरीत, **Llama 3.1 8B** (**37.22 GB**) और **Qwen3-8B** (**41.30 GB**) को FP8 KV के साथ भी उसी 128K concurrency = 4 कार्यभार के लिए **48 GB GPU** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) चाहिए।

### हाई कॉन्करेंसी पर Gemma 3 12B को Qwen3-14B से अधिक VRAM क्यों चाहिए?
**सीधा उत्तर:** यद्यपि **Gemma 3 12B** के INT4 वेट्स छोटे हैं (**6.10 GB** बनाम Qwen3-14B के **7.40 GB**), इसका GQA अटेंशन लेआउट प्रति टोकन अधिक KV हेड्स/लेयर्स का उपयोग करता है। **32K कॉन्टेक्स्ट और concurrency = 4** पर Gemma 3 12B को FP16 KV के साथ **55.41 GB** (या FP8 KV के साथ **31.41 GB**, जो **32 GB [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट होता है) चाहिए, जबकि Qwen3-14B को **28.77 GB** / **18.77 GB** चाहिए।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस और vLLM के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM होस्टिंग](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [GPU रेंटल (हिन्दी)](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
