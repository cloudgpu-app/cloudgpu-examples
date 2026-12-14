# डेटा सेंटर GPU साइज़िंग गाइड: ओपन-वेट LLM के लिए H100 (80GB) बनाम H200 (141GB) बनाम B200 (192GB) (2026)

[← डेटासेट README पर वापस जाएं (हिन्दी)](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [टेंसर पैरेललिज़्म TP (हिन्दी)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.hi.md) | [प्रमुख मॉडल VRAM तुलना (हिन्दी)](./FLAGSHIP-LLM-VRAM-COMPARISON.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। 70B–671B ओपन-वेट LLM डिप्लॉय करने वाली इंजीनियरिंग टीमें अक्सर **80 GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))**, **141 GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))**, और **192 GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** GPU के बीच सिंगल-कार्ड और मल्टी-GPU क्षमता की तुलना करती हैं।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) और **GPU-टियर फ़िट सारांश** (`open_llm_vram_gpu_fit_summary.csv`, concurrency = 1) से लिए गए हैं, जिसका पुनरुत्पादनीय सूत्र है: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`।

---

## 1. 100-मॉडल सिंगल-GPU कवरेज: 80GB बनाम 141GB बनाम 192GB

| GPU टियर | INT4 (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) |
|---|---|---|---|
| **80 GB (A100 / H100)** | 90 / 89 / 85 | 83 / 77 / 75 | 75 / 73 / 60 |
| **141 GB (H200)** | 91 / 91 / 90 | 89 / 88 / 88 | 77 / 77 / 77 |
| **192 GB (B200)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** |

---

## 2. प्रत्येक टियर एकल GPU पर क्या अनलॉक करता है (बिना टेंसर पैरेललिज़्म के)

- **80 GB ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - **Llama 3.3 70B** को **FP8 8K** (**77.63 GB**) या **INT4 128K** (**78.06 GB**) पर चलाता है।
  - **Gemma 3 27B** को **FP16 32K** (**74.04 GB**) या **INT4 128K** (**77.39 GB**) पर चलाता है।
- **141 GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - 80 GB की तुलना में **32K FP8 पर +11 मॉडल** (`77 → 88`) और **128K FP16 पर +17 मॉडल** (`60 → 77`) अनलॉक करता है।
  - **Llama 3.3 70B FP8 पूर्ण 128K** (**115.13 GB**) और **Qwen3-235B-A22B INT4 32K तक** (**130.25 GB**) को **1× GPU** पर चलाता है।
- **192 GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):**
  - 80 GB की तुलना में **128K FP16 पर +22 मॉडल** (`60 → 82`) अनलॉक करता है।
  - **Llama 3.3 70B FP16 पूर्ण 128K** (**189.26 GB**) और **Qwen3-235B-A22B INT4 पूर्ण 128K** (**147.88 GB**) को **1× GPU** पर चलाता है।
  - **DeepSeek-R1 671B** के लिए मल्टी-GPU क्लस्टर आकार आधा करता है: INT4 के लिए **2× B200** (32K पर 355.42 GB) और FP8 के लिए **4× B200** (32K पर 707.69 GB)।

---

## 3. अपने डेटा सेंटर GPU डिप्लॉयमेंट की योजना बनाएं

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **डेटा सेंटर GPU टियर:** [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
