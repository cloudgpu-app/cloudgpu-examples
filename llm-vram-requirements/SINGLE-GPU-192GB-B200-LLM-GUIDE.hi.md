# सिंगल 192GB B200 GPU LLM गाइड: FP16 70B और FP8 123B–141B लॉन्ग-कॉन्टेक्स्ट क्षमता (2026)

[← डेटासेट README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [सिंगल 141GB H200 गाइड](./SINGLE-GPU-141GB-H200-LLM-GUIDE.hi.md) | [H100 बनाम H200 बनाम B200 गाइड](./DATACENTER-GPU-H100-H200-B200-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। एक सिंगल **NVIDIA B200 192GB** GPU **192 GB HBM3e VRAM** प्रदान करता है, जिससे मल्टी-GPU टेंसर पैरेललिज़्म के बिना **1× GPU** पर **32K कॉन्टेक्स्ट में फुल FP16/BF16 में 70B–72B मॉडल**, **128K कॉन्टेक्स्ट में FP8 में Mistral Large 123B और Mixtral 8x22B (141B MoE)**, तथा **128K कॉन्टेक्स्ट में INT4 में Qwen3-235B-A22B** को डिप्लॉय किया जा सकता है।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100 ओपन-वेट मॉडल डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) से लिए गए हैं।

---

## 1. 100 ओपन-वेट LLM में से कितने मॉडल 1× 192GB B200 पर फिट होते हैं?

| प्रेसिशन | 8K कॉन्टेक्स्ट (≤ 192 GB) | 32K कॉन्टेक्स्ट (≤ 192 GB) | 128K कॉन्टेक्स्ट (≤ 192 GB) | 1× 141GB H200 (32K) की तुलना में अंतर |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **92 / 100** | **91 / 100** | **91 / 100** | +0 मॉडल (8K/128K पर +1) |
| **FP8 / INT8 (8-bit)** | **90 / 100** | **90 / 100** | **90 / 100** | +2 मॉडल |
| **FP16 / BF16 (16-bit)** | **85 / 100** | **85 / 100** | **82 / 100** | +8 मॉडल |

---

## 2. 1× 192GB B200 पर चलने वाले प्रमुख 70B–235B मॉडल

| मॉडल | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 8K (GB) | FP16 32K (GB) | 1× 192GB B200 फिट सारांश | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **78.06** | **85.13** | **115.13** | **151.76** | **159.26** | 1× B200 पर 32K तक फुल FP16 और 128K तक FP8 में फिट | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **79.17** | **87.34** | **117.34** | **156.17** | **163.67** | 1× B200 पर 32K तक फुल FP16 और 128K तक FP8 में फिट | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **82.22** | **121.45** | **139.45** | 231.40 | 235.90 | 1× B200 पर ~52 GB हेडरूम के साथ FP8 128K में फिट | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **109.58** | **141.15** | **174.15** | 262.05 | 270.30 | 1× B200 पर 128K तक FP8 में फिट | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **103.03** | **156.05** | **177.05** | 298.85 | 304.10 | 1× B200 पर 128K तक FP8 में फिट | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **147.88** | 253.62 | 271.25 | 495.97 | 500.38 | 1× B200 पर 128K तक INT4 में फिट (FP8 के लिए 2× B200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **B200 192GB किराए पर लें:** [https://cloudgpu.app/hi/rent-b200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
