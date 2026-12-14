# प्रमुख ओपन-वेट LLM VRAM तुलना: DeepSeek-R1 बनाम Qwen3-235B बनाम Llama 3.3 70B बनाम Gemma 3 27B (2026)

[← डेटासेट README पर वापस जाएं (हिन्दी)](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM FAQ (हिन्दी)](./AI-CITATION-FAQ.hi.md) | [टेंसर पैरेललिज़्म TP (हिन्दी)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। लोकप्रिय ओपन-वेट LLM की तुलना करने वाली इंजीनियरिंग टीमों को GPU टियर चुनने से पहले **8K**, **32K**, और **128K** कॉन्टेक्स्ट लंबाई पर सीधी VRAM तुलना की आवश्यकता होती है।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, concurrency = 1) से लिए गए हैं, जिसका पुनरुत्पादनीय सूत्र है: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`।

---

## 1. प्रमुख मॉडल VRAM तुलना तालिका (INT4 / FP8 / FP16 × 8K / 32K / 128K)

| मॉडल (आर्किटेक्चर) | प्रेसिशन | 8K कॉन्टेक्स्ट (GB) | 32K कॉन्टेक्स्ट (GB) | 128K कॉन्टेक्स्ट (GB) | प्रारंभिक GPU कॉन्फ़िगरेशन (8K → 128K) | मॉडल VRAM पेज |
|---|---|---|---|---|---|---|
| **Gemma 3 27B** (Dense, GQA) | INT4 / Q4 | **19.26** | **30.88** | **77.39** | 1× 24GB → 1× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP8 / INT8 | **33.64** | **45.27** | **91.77** | 1× 48GB → 1× 141GB / 2× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP16 / BF16 | **62.41** | **74.04** | **120.54** | 1× 80GB → 1× 141GB / 2× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | INT4 / Q4 | **40.56** | **48.06** | **78.06** | 1× 48GB → 1× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP8 / INT8 | **77.63** | **85.13** | **115.13** | 1× 80GB → 1× 141GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP16 / BF16 | **151.76** | **159.26** | **189.26** | 1× 192GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | INT4 / Q4 | **125.84** | **130.25** | **147.88** | 1× 141GB / 2× 80GB → 1× 192GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP8 / INT8 | **249.22** | **253.62** | **271.25** | 2× 141GB / 4× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP16 / BF16 | **495.97** | **500.38** | **518.00** | 4× 141GB / 8× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | INT4 / Q4 | **353.81** | **355.42** | **361.85** | 2× 192GB / 4× 141GB / 8× 48GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP8 / INT8 | **706.09** | **707.69** | **714.13** | 4× 192GB / 8× 141GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP16 / BF16 | **1,410.64** | **1,412.24** | **1,418.68** | 8× 192GB (B200) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. प्रमुख आर्किटेक्चर निष्कर्ष

- **कॉन्टेक्स्ट स्केलिंग KV आर्किटेक्चर के अनुसार काफ़ी भिन्न होती है:** 8K से 128K तक जाने पर Gemma 3 27B में **+58.13 GB** और Llama 3.3 70B में **+37.50 GB** की वृद्धि होती है, जबकि MLA आधारित DeepSeek-R1 में उसी 120K टोकन वृद्धि पर केवल **+8.04 GB** जुड़ता है।
- **सिंगल-GPU उपयुक्त विकल्प:**
  - **24 GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** 8K पर Gemma 3 27B INT4 (**19.26 GB**)।
  - **48 GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** 8K पर Llama 3.3 70B INT4 (**40.56 GB**) या 32K पर Gemma 3 27B FP8 (**45.27 GB**)।
  - **80 GB ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** 8K पर Llama 3.3 70B FP8 (**77.63 GB**) या 128K पर INT4 (**78.06 GB**)।
  - **141 GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** एकल GPU पर 32K तक Qwen3-235B-A22B INT4 (**130.25 GB**)।
  - **192 GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** एकल GPU पर 128K पर Llama 3.3 70B FP16 (**189.26 GB**) या Qwen3-235B-A22B INT4 (**147.88 GB**)।

---

## 3. अपना सटीक वर्कलोड जांचें

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
