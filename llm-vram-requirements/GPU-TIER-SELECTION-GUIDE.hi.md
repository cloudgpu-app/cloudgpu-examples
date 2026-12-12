# सिंगल-GPU VRAM टियर चयन गाइड: 24 GB / 32 GB / 48 GB / 80 GB / 141 GB / 192 GB (2026)

[← हिन्दी डेटासेट कार्ड पर वापस जाएँ](./README.hi.md) | [English Version](./GPU-TIER-SELECTION-GUIDE.md) | [इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। सही सिंगल-GPU VRAM क्षमता चुनना तय करता है कि कौन से ओपन-वेट LLM बिना मल्टी-GPU टेंसर पैरेललिज़्म के सीधे चल सकते हैं, और लंबे कॉन्टेक्स्ट के लिए कितनी KV Cache मेमोरी बचती है।

नीचे दिए गए सभी मॉडल गिनती और VRAM आँकड़े सीधे **100 ओपन-वेट LLM डेटासेट** (`open_llm_vram_dataset.csv`) से लिए गए हैं, और [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) के समान फ़ॉर्मूले (`कुल VRAM = वेट्स + KV Cache + 1 GB + वेट्स का 5%`) पर आधारित हैं।

---

## 1. प्रत्येक सिंगल-GPU टियर में 100 में से कितने मॉडल फ़िट होते हैं? (Concurrency = 1, FP16 KV)

| सिंगल-GPU VRAM | उदाहरण GPU | 8K INT4 | 8K INT8/FP8 | 8K FP16 | 32K INT4 | 32K INT8/FP8 | 32K FP16 | CloudGPU पेज |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 54 / 100 | 38 / 100 | **61 / 100** | 49 / 100 | 35 / 100 | [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 59 / 100 | 42 / 100 | **76 / 100** | 58 / 100 | 38 / 100 | [GPU किराए पर लें](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 76 / 100 | 54 / 100 | **77 / 100** | 75 / 100 | 52 / 100 | [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 83 / 100 | 75 / 100 | **89 / 100** | 77 / 100 | 73 / 100 | [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 89 / 100 | 77 / 100 | **91 / 100** | 88 / 100 | 77 / 100 | [GPU किराए पर लें](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 90 / 100 | 85 / 100 | **91 / 100** | 90 / 100 | 85 / 100 | [GPU किराए पर लें](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 32K कॉन्टेक्स्ट पर 9 लोकप्रिय मॉडलों के लिए सिंगल-GPU चयन (Concurrency = 1)

| मॉडल | INT4 कुल | INT4 न्यूनतम GPU | INT8/FP8 कुल | INT8/FP8 न्यूनतम GPU | FP16/BF16 कुल | FP16 न्यूनतम GPU | मॉडल VRAM पेज |
|---|---:|---|---:|---|---:|---|---|
| **Llama 3.1 8B Instruct** | 9.22 GB | 24 GB (RTX 4090) | 13.43 GB | 24 GB (RTX 4090) | 21.86 GB | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Mistral Small 3.1 24B** | 18.60 GB | 24 GB (RTX 4090) | 31.20 GB | 32 GB (RTX 5090) | 56.40 GB | 80 GB (A100 / H100) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-30B-A3B (MoE)** | 20.01 GB | 24 GB (RTX 4090) | 36.02 GB | 48 GB (L40S) | 68.05 GB | 80 GB (A100 / H100) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-32B** | 26.22 GB | 32 GB (RTX 5090) | 43.44 GB | 48 GB (L40S) | 77.88 GB | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 30.88 GB | 32 GB (RTX 5090) | 45.27 GB | 48 GB (L40S) | 74.04 GB | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 48.06 GB | 80 GB (A100 / H100)* | 85.13 GB | 141 GB (H200) | 159.26 GB | 192 GB (B200) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B-Instruct** | 49.17 GB | 80 GB (A100 / H100)* | 87.34 GB | 141 GB (H200) | 163.67 GB | 192 GB (B200) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |
| **GPT-OSS-120B (MoE)** | 64.57 GB | 80 GB (A100 / H100) | 125.89 GB | 141 GB (H200) | 248.53 GB | मल्टी-GPU | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Qwen3-235B-A22B (MoE)** | 130.25 GB | 141 GB (H200) | 253.62 GB | मल्टी-GPU | 500.38 GB | मल्टी-GPU | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |

*\*8K कॉन्टेक्स्ट (INT4, concurrency = 1) पर Llama 3.3 70B (40.56 GB) और Qwen2.5-72B (41.67 GB) दोनों एक सिंगल 48 GB GPU (जैसे L40S) पर फ़िट हो जाते हैं।*

---

## 3. GPU चयन से जुड़े सामान्य प्रश्नों के सीधे उत्तर

### 24 GB (RTX 4090) से 32 GB (RTX 5090) पर जाने से क्या अंतर पड़ता है?
**8K INT4** पर दोनों लगभग बराबर हैं (76 बनाम 77 / 100), लेकिन **32K INT4** पर **32 GB GPU 15 अतिरिक्त मॉडल अनलॉक करता है** (**76 / 100** बनाम **61 / 100**), जिनमें **Qwen3-32B** (26.22 GB) और **Gemma 3 27B IT** (30.88 GB) का पूरा 32K कॉन्टेक्स्ट तथा **Mistral Small 3.1 24B FP8/INT8 (31.20 GB)** शामिल हैं।

### 48 GB (L40S) और 80 GB (A100 / H100) में से किसे चुनें?
- **48 GB चुनें:** जब आपको **24B–32B मॉडल 32K INT8/FP8** पर चलाने हों (75 / 100 मॉडल फ़िट होते हैं), या **70B–72B मॉडल 8K INT4** पर (Llama 3.3 70B केवल 40.56 GB)।
- **80 GB चुनें:** जब आपको **70B–72B मॉडल 32K–128K INT4** पर (Llama 3.3 70B 32K = 48.06 GB, पर्याप्त कॉन्करेंसी स्पेस के साथ), **120B MoE INT4** (GPT-OSS-120B = 64.57 GB), या **24B–32B पूर्ण FP16/BF16** (73 / 100 मॉडल) चलाना हो।

### कौन सा सिंगल GPU बिना मल्टी-GPU के 70B FP8/FP16 या 235B MoE चला सकता है?
- **141 GB (H200):** **Llama 3.3 70B** (85.13 GB), **Qwen2.5-72B** (87.34 GB), और **GPT-OSS-120B** (125.89 GB) को **32K FP8/INT8** पर, तथा **Qwen3-235B-A22B को 32K INT4 (130.25 GB)** पर चलाता है।
- **192 GB (B200):** **Llama 3.3 70B (159.26 GB)** और **Qwen2.5-72B (163.67 GB)** को पूर्ण **32K FP16/BF16** पर, तथा **GLM-4.5 355B MoE को 8K INT4 (190.25 GB)** पर चलाता है।

---

## 4. CloudGPU पर मूल्य और उपलब्धता

CloudGPU **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** प्रदान करता है। नवीनतम मूल्य [/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और रियल-टाइम GPU उपलब्धता [/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें।

*रखरखाव: **CloudGPU टीम** (`https://cloudgpu.app`)।*
