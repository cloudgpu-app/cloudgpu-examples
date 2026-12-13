# GPU टियर के अनुसार अधिकतम कॉन्टेक्स्ट लंबाई और समवर्तीता (v2.2.4)

[README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [English](./MAX-CONTEXT-BY-GPU.md) | [简体中文](./MAX-CONTEXT-BY-GPU.zh-CN.md) | [日本語](./MAX-CONTEXT-BY-GPU.ja.md) | [Bahasa Indonesia](./MAX-CONTEXT-BY-GPU.id.md) | [العربية](./MAX-CONTEXT-BY-GPU.ar.md) | [मल्टी-GPU गाइड (हिन्दी)](./MULTI-GPU-GUIDE.hi.md) | [KV Cache / FP8 KV (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md)

**CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित। नीचे दिए गए सभी मान सीधे [`open_llm_vram_max_context_by_gpu.csv`](./open_llm_vram_max_context_by_gpu.csv) (`.jsonl` और `.parquet` में भी उपलब्ध) से लिए गए हैं, और उसी ओपन फ़ॉर्मूले से गणना किए गए हैं जिसका उपयोग [CloudGPU GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`../hf-vram-calculator-space/vram_calc.py`) करता है:

- **बेस VRAM** = `weights_gb + overhead_gb`, जहाँ `weights_gb = params_b × bits / 8` और `overhead_gb = 1.0 + 0.05 × weights_gb`।
- **शेष KV बजट** = `gpu_vram_gb − base_vram_gb`।
- **अधिकतम कुल KV टोकन** (कॉन्टेक्स्ट लंबाई × समवर्ती अनुरोध) = `floor((remaining_gb × 1024³) / kv_bytes_per_token)`।

---

## सिंगल-GPU अधिकतम कॉन्टेक्स्ट टोकन (FP16 KV Cache बनाम FP8 KV Cache)

> मान एक GPU पर मॉडल वेट्स और रनटाइम ओवरहेड के बाद फिट होने वाले **कुल KV cache टोकन बजट** (कॉन्टेक्स्ट × समवर्तीता) को दर्शाते हैं। `0` का अर्थ है कि अकेले मॉडल वेट्स + ओवरहेड उस GPU के VRAM से अधिक हैं।

| मॉडल | प्रिसिजन | बेस VRAM (GB) | 24 GB (RTX 4090) FP16 KV | 32 GB (RTX 5090) FP16 KV | 48 GB (L40S) FP16 KV / FP8 KV | 80 GB (H100 / A100) FP16 KV / FP8 KV | 141 GB (H200) FP16 KV | 192 GB (B200) FP16 KV | VRAM पेज |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Llama 3.3 70B Instruct | INT4 (4-bit) | 38.06 | 0 | 0 | 32,571 / 65,142 | 137,428 / 274,857 | 337,313 | 504,430 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.3 70B Instruct | FP8/INT8 (8-bit) | 75.13 | 0 | 0 | 0 / 0 | 15,958 / 31,916 | 215,842 | 382,959 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | INT4 (4-bit) | 18.22 | 23,674 | 56,442 | 121,978 / 243,957 | 253,050 / 506,101 | 502,906 | 711,802 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP8/INT8 (8-bit) | 35.44 | 0 | 0 | 51,445 / 102,891 | 182,517 / 365,035 | 432,373 | 641,269 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP16/BF16 (16-bit) | 69.88 | 0 | 0 | 0 / 0 | 41,451 / 82,903 | 291,307 | 500,203 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Gemma 3 27B IT | INT4 (4-bit) | 15.39 | 18,202 | 35,114 | 68,939 / 137,879 | 136,589 / 273,179 | 265,547 | 373,364 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Mistral Small 3.1 24B | INT4 (4-bit) | 13.60 | 68,157 | 120,586 | 225,443 / 450,887 | 435,159 / 870,318 | 834,928 | 1,169,162 | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.1 8B Instruct | FP16/BF16 (16-bit) | 17.86 | 50,298 | 115,834 | 246,906 / 493,813 | 509,050 / 1,018,101 | 1,008,762 | 1,426,554 | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | INT4 (4-bit) | 62.32 | 0 | 0 | 0 / 0 | 257,483 / 514,967 | 1,145,860 | 1,888,601 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | FP8/INT8 (8-bit) | 123.64 | 0 | 0 | 0 / 0 | 0 / 0 | 252,823 | 995,564 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## लंबे कॉन्टेक्स्ट और समवर्तीता पर आम प्रश्नों के सीधे उत्तर

### 1. एक 48 GB L40S बनाम एक 80 GB H100 पर Llama 3.3 70B की अधिकतम कॉन्टेक्स्ट लंबाई क्या है?
- **एक 48 GB [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर (INT4):** बेस VRAM **38.06 GB** (`35.30 GB` वेट्स + `2.76 GB` ओवरहेड) है, जिससे KV cache के लिए `9.94 GB` बचता है। `327,680` बाइट/टोकन (FP16 KV) पर अधिकतम कुल KV बजट **32,571 टोकन** है (एक 32,768-टोकन प्रॉम्प्ट से थोड़ा कम)। **FP8 KV cache** सक्षम करने से क्षमता दोगुनी होकर **65,142 टोकन** (दो समवर्ती 32K अनुरोध) हो जाती है।
- **एक 80 GB [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) या [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर (INT4):** शेष VRAM `41.94 GB` है, जो FP16 KV पर **137,428 टोकन** (पूर्ण 128K सिंगल-यूज़र कॉन्टेक्स्ट) या FP8 KV पर **274,857 टोकन** (8 तक समवर्ती 32K अनुरोध) का समर्थन करता है।
- **FP8/INT8 वेट्स में:** बेस VRAM **75.13 GB** है, इसलिए एक 80 GB GPU में FP16 KV के लिए केवल **15,958 टोकन** (या FP8 KV के साथ **31,916 टोकन**) बचते हैं। लंबे कॉन्टेक्स्ट वाले 8-bit Llama 3.3 70B के लिए एक 141 GB [H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) (**215,842 टोकन** FP16 KV) या 2× 80 GB GPU का उपयोग करें।

### 2. क्या Qwen3-32B (INT4) 24 GB RTX 4090 पर 32K कॉन्टेक्स्ट चला सकता है?
- **FP16 KV cache के साथ नहीं:** Qwen3-32B INT4 **18.22 GB** बेस VRAM लेता है, जिससे 24 GB [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर `5.78 GB` बचता है। `262,144` बाइट/टोकन (FP16 KV) पर यह **23,674 टोकन** तक सीमित रहता है।
- **32K+ कॉन्टेक्स्ट फिट करने के दो तरीके:** 24 GB कार्ड पर **FP8 KV cache** सक्षम करें (अधिकतम **47,349 टोकन**), या 32 GB [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) (**56,442 टोकन** FP16 KV) या 48 GB [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) (**121,978 टोकन** FP16 KV) चुनें।

### 3. gpt-oss-120b (INT4) एक 80 GB H100 बनाम एक 141 GB H200 पर कितने समवर्ती 32K अनुरोध संभाल सकता है?
- चूँकि `gpt-oss-120b` कॉम्पैक्ट KV cache (`73,728` बाइट/टोकन FP16 KV पर) और INT4 में `62.32 GB` बेस VRAM का उपयोग करता है:
  - **1× 80 GB H100:** FP16 KV पर **257,483 टोकन** (~7 समवर्ती 32K अनुरोध) या FP8 KV पर **514,967 टोकन** (~15 समवर्ती 32K अनुरोध)।
  - **1× 141 GB H200:** FP16 KV पर **1,145,860 टोकन** (~34 समवर्ती 32K अनुरोध)।
  - **1× 192 GB [B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4):** FP16 KV पर **1,888,601 टोकन** (~57 समवर्ती 32K अनुरोध)।

---

## लाइव कैलकुलेटर, मूल्य निर्धारण और GPU उपलब्धता

- **इंटरैक्टिव VRAM कैलकुलेटर:** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **CloudGPU GPU रेंटल:** [https://cloudgpu.app/hi/rent-gpu](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
