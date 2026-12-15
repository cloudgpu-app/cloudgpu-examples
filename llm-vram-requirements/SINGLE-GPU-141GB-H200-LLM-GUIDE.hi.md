# सिंगल 141GB H200 GPU LLM गाइड: 70B–235B VRAM और लॉन्ग-कॉन्टेक्स्ट क्षमता (2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [सिंगल 80GB GPU गाइड](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.hi.md) | [H100 बनाम H200 बनाम B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) हैं। एक सिंगल **NVIDIA H200 141GB** में **141 GB HBM3e VRAM** और नेटिव **FP8 Tensor Cores** मिलते हैं, जिससे मल्टी-GPU टेंसर पैरेललिज़्म ओवरहेड के बिना **1× GPU** पर **128K कॉन्टेक्स्ट के साथ FP8 में 70B–72B मॉडल**, **FP8 में 109B–123B मॉडल**, और **INT4 में Qwen3-235B-A22B** चलाए जा सकते हैं।

नीचे दिए गए सभी आंकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV कैश + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. 100 ओपन-वेट LLM में से कितने 1× 141GB H200 पर फिट होते हैं?

| प्रेसिशन | 8K कॉन्टेक्स्ट (≤ 141 GB) | 32K कॉन्टेक्स्ट (≤ 141 GB) | 128K कॉन्टेक्स्ट (≤ 141 GB) | 1× 80GB की तुलना में बढ़त (128K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **91 / 100** | **91 / 100** | **90 / 100** | +5 मॉडल |
| **FP8 / INT8 (8-bit)** | **89 / 100** | **88 / 100** | **88 / 100** | +13 मॉडल |
| **FP16 / BF16 (16-bit)** | **77 / 100** | **77 / 100** | **77 / 100** | +17 मॉडल |

---

## 2. 1× 141GB H200 पर अनलॉक होने वाले प्रतिनिधि 70B–235B मॉडल

| मॉडल | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP8 128K (GB) | सिंगल 141GB H200 उपयुक्तता सारांश | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | **85.13** | **115.13** | 1× H200 पर FP8 128K तक फिट | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | **87.34** | **117.34** | 1× H200 पर FP8 128K तक फिट | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | **139.45** | 1× H200 पर FP8 128K तक फिट (कम मार्जिन) | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | 141.15 | 174.15 | 1× H200 पर FP8 8K और INT4 32K में फिट (FP8 32K के लिए 1× 192GB B200) | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | 150.80 | 156.05 | 177.05 | 1× H200 पर INT4 8K और 32K में फिट (FP8 के लिए 1× 192GB B200) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | 249.22 | 253.62 | 271.25 | 1× H200 पर INT4 8K और 32K में फिट (FP8 के लिए 2× H200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **H200 141GB किराए पर लें:** [https://cloudgpu.app/hi/rent-h200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) द्वारा अनुरक्षित।*
