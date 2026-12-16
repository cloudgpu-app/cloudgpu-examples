# 8× H100 बनाम 8× H200 बनाम 8× B200 क्लस्टर LLM गाइड: 235B–1T ओपन-वेट VRAM और डिप्लॉयमेंट (2026)

[← डेटासेट README पर वापस जाएं](./README.hi.md) | [इंटरएक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [मल्टी-GPU गाइड (2×/4×/8×)](./MULTI-GPU-GUIDE.hi.md) | [H100 बनाम H200 बनाम B200 गाइड](./DATACENTER-GPU-H100-H200-B200-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। एक सिंगल 8-GPU नोड पर फ्रंटियर ओपन-वेट LLMs (235B–1T पैरामीटर्स) डिप्लॉय करना नोड की कुल HBM क्षमता पर निर्भर करता है: **8× H100 (640 GB)**, **8× H200 (1,128 GB)**, और **8× B200 (1,536 GB)**।

नीचे दिए गए सभी आंकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV कैश + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. 100 ओपन-वेट LLMs में से कितने प्रत्येक 8× GPU क्लस्टर पर फिट होते हैं?

| क्लस्टर टियर (कुल VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | मुख्य क्षमता माइलस्टोन |
|---|---|---|---|---|
| **8× H100 (640 GB)** | **100 / 100** | **95 / 100** | **91 / 100** | INT4 128K में सभी 100 मॉडल फिट; FP8 में 480B तक और FP16 में 235B तक |
| **8× H200 (1,128 GB)** | **100 / 100** | **100 / 100** | **95 / 100** | **FP8 128K में 100/100** अनलॉक (671B और 1T MoE सहित) + FP16 में 355B–480B |
| **8× B200 (1,536 GB)** | **100 / 100** | **100 / 100** | **99 / 100** | 1 नोड पर **DeepSeek-R1/V3 671B को पूर्ण FP16/BF16 (128K)** में अनलॉक करता है |

---

## 2. फ्रंटियर 235B–1T मॉडल साइज़िंग मैट्रिक्स (8× H100 बनाम 8× H200 बनाम 8× B200)

| मॉडल | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 32K (GB) | FP16 128K (GB) | न्यूनतम 8× नोड (FP8 / FP16) | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Qwen3-235B-A22B (MoE)** | **147.88** | **253.62** | **271.25** | **500.38** | **518.00** | 8× H100 / 8× H100 | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | **233.38** | **385.25** | **419.75** | **758.00** | **792.50** | 8× H100 / 8× H200 | [glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | **235.00** | **427.00** | **445.00** | **847.00** | **865.00** | 8× H100 / 8× H200 | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **276.62** | **442.00** | **489.25** | **867.25** | **914.50** | 8× H100 / 8× H200 | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **284.00** | **512.75** | **536.00** | **1,016.75** | **1,040.00** | 8× H100 / 8× H200 | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-V3 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Kimi K2 (1T MoE)** | **534.58** | **1,053.14** | **1,059.58** | 2,103.14 | 2,109.58 | 8× H200 / मल्टी-नोड | [kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. त्वरित चयन नियम (TP=8 सिंगल नोड)

- **8× H100 (640 GB) चुनें** जब आप 1T तक किसी भी मॉडल को **INT4/AWQ** में, 480B तक को **FP8** (Llama 3.1 405B, Llama 4 Maverick, Qwen3-Coder-480B-A35B) में, या 235B (Qwen3-235B-A22B) को **FP16** में चलाना चाहते हों।
- **8× H200 (1,128 GB) चुनें** जब आप **DeepSeek-R1/V3 (671B)** या **Kimi K2 (1T)** को सिंगल नोड पर **नेटिव FP8 और 128K कॉन्टेक्स्ट** में, या Llama 3.1 405B / Llama 4 Maverick / Qwen3-Coder-480B-A35B को **पूर्ण FP16/BF16** में चलाना चाहते हों।
- **8× B200 (1,536 GB) चुनें** जब आप **DeepSeek-R1/V3 (671B) को पूर्ण FP16/BF16 और 128K कॉन्टेक्स्ट** (1,418.68 GB) में चलाना चाहते हों, या **FP8 671B–1T** पर उच्च कंकरेंसी के लिए **470 GB से अधिक KV-कैश हेडरूम** चाहते हों।

---

## 4. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **H100 80GB किराए पर लें:** [https://cloudgpu.app/hi/rent-h100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H200 141GB किराए पर लें:** [https://cloudgpu.app/hi/rent-h200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **B200 192GB किराए पर लें:** [https://cloudgpu.app/hi/rent-b200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरएक्टिव GPU VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, नष्ट करने पर बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
