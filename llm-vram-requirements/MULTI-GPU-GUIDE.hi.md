# मल्टी-GPU LLM VRAM प्लानिंग गाइड: 2× / 4× / 8× टेंसर पैरेललिज़्म (2026)

[← हिन्दी डेटासेट कार्ड पर वापस जाएँ](./README.hi.md) | [English Version](./MULTI-GPU-GUIDE.md) | [इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। नीचे दिए गए सभी आँकड़े सीधे ओपन डेटासेट [`open_llm_vram_multi_gpu.csv`](./open_llm_vram_multi_gpu.csv) (`32K` कॉन्टेक्स्ट, `concurrency = 1`, FP16 KV Cache) से लिए गए हैं और [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) के समान फ़ॉर्मूले का उपयोग करते हैं:

- **मॉडल वेट्स (GB)** = `पैरामीटर (B) × बिट्स ÷ 8`
- **KV Cache (GB)** = आधिकारिक `config.json` पर आधारित GQA / MHA / MLA फ़ॉर्मूला
- **रनटाइम ओवरहेड (GB)** = `1.0 GB + वेट्स का 5%`
- **न्यूनतम GPU संख्या** = सबसे छोटा 2-की-घात कॉन्फ़िगरेशन (`1`, `2`, `4`, `8`; 8-GPU नोड से अधिक होने पर `>8`)

---

## 1. लोकप्रिय ओपन-वेट LLM मल्टी-GPU मैट्रिक्स (32K कॉन्टेक्स्ट, Concurrency = 1)

| मॉडल | प्रेसिशन | कुल VRAM (GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | L40S (48 GB) | H100 (80 GB) | H200 (141 GB) | B200 (192 GB) | मॉडल VRAM पेज |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1412.24** | >8 | >8 | >8 | >8 | >8 | **8×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | **8×** | **4×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **355.42** | >8 | >8 | **8×** | **8×** | **4×** | **2×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | **8×** | **8×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | INT4 / Q4 | **229.38** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | INT4 / Q4 | **130.25** | **8×** | **8×** | **4×** | **2×** | **1×** | **1×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | FP16 / BF16 | **248.53** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | FP8 / INT8 | **125.89** | **8×** | **4×** | **4×** | **2×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | INT4 / Q4 | **64.57** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B** | FP16 / BF16 | **159.26** | **8×** | **8×** | **4×** | **2×** | **2×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | FP8 / INT8 | **85.13** | **4×** | **4×** | **2×** | **2×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **48.06** | **4×** | **2×** | **2×** | **1×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | FP16 / BF16 | **77.88** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **43.44** | **2×** | **2×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **26.22** | **2×** | **1×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

---

## 2. मल्टी-GPU प्रश्नों के सीधे उत्तर

### DeepSeek-R1 (671B) चलाने के लिए कितने GPU चाहिए?
- **नेटिव FP8 (707.69 GB @ 32K):** **8× H200 (1,128 GB)** या **4× B200 (768 GB)**। एक 8× H100 (640 GB) नोड FP8 वेट्स + KV Cache + ओवरहेड के लिए पर्याप्त नहीं है।
- **INT4 / Q4 (355.42 GB):** **8× L40S (384 GB)**, **8× H100 (640 GB)**, **4× H200 (564 GB)**, या **2× B200 (384 GB)** पर चलता है।
- **FP16 / BF16 (1,412.24 GB):** **8× B200 (1,536 GB)**।

### क्या 2× RTX 4090 (48 GB) या 2× RTX 5090 (64 GB) पर Llama 3.3 70B चल सकता है?
- **32K कॉन्टेक्स्ट** पर **Llama 3.3 70B INT4** को **48.06 GB** चाहिए (48 GB से थोड़ा अधिक); **8K** (40.56 GB) पर यह **2× RTX 4090** में स्थिर चलता है।
- **2× RTX 5090 (64 GB)** पर 32K कॉन्टेक्स्ट के बाद भी लगभग 15.94 GB स्पेस बचता है।

### Qwen3-235B-A22B के लिए कितने H100 या H200 चाहिए?
- **INT4 (130.25 GB):** **1× H200 (141 GB)**, **1× B200 (192 GB)**, या **2× H100 (160 GB)**।
- **FP8 (253.62 GB):** **4× H100 (320 GB)**, **2× H200 (282 GB)**, या **2× B200 (384 GB)**।
- **FP16 / BF16 (500.38 GB):** **8× H100 (640 GB)**, **4× H200 (564 GB)**, या **4× B200 (768 GB)**।

---

## 3. CloudGPU पर मूल्य और उपलब्धता

CloudGPU **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** प्रदान करता है। नवीनतम मूल्य [/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और रियल-टाइम GPU उपलब्धता [/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें।

*रखरखाव: **CloudGPU टीम** (`https://cloudgpu.app`)।*
