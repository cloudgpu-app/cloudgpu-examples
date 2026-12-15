# Gemma 3 और Mistral / Mixtral संपूर्ण परिवार VRAM और GPU डिप्लॉयमेंट गाइड (4B–141B MoE, 2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM गाइड](./MOE-VRAM-GUIDE.hi.md) | [सिंगल-GPU चयन गाइड](./GPU-TIER-SELECTION-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) हैं। **Google Gemma 3** (4B / 12B / 27B) और **Mistral / Mixtral** (7B / 12B / 24B / 46.7B MoE / 123B / 141B MoE) दोनों सिंगल-GPU और 2× GPU इंस्टेंस पर व्यापक रूप से डिप्लॉय किए जाते हैं। ध्यान रखें कि 32K कॉन्टेक्स्ट पर **Gemma 3** का KV कैश उपयोग समतुल्य Mistral मॉडल से अधिक होता है, जबकि **Mixtral 8x7B** और **Mixtral 8x22B** सभी कुल पैरामीटर VRAM में लोड करते हैं।

नीचे दिए गए सभी आंकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV कैश + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. Gemma 3 और Mistral / Mixtral VRAM मैट्रिक्स (8K और 32K कॉन्टेक्स्ट)

| मॉडल | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | अनुशंसित GPU कॉन्फ़िगरेशन | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Gemma 3 4B** | **4.32** | **7.51** | 6.58 | 9.77 | 11.09 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 12B** | **10.40** | **19.41** | 16.81 | 25.81 | 29.62 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 32K) / 1× 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral 7B Instruct v0.3** | **5.81** | **8.81** | 9.61 | 12.61 | 17.23 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [mistral-7b](https://cloudgpu.app/vram/mistral-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral NeMo 12B** | **8.65** | **12.40** | 15.06 | 18.81 | 27.87 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4/FP8) / 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP16 8K) | [mistral-nemo-12b](https://cloudgpu.app/vram/mistral-nemo-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Small 3.1 24B** | **14.85** | **18.60** | 27.45 | 31.20 | 52.65 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | 51.04 | 54.04 | 100.07 | 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | **141.15** | 262.05 | 1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) / 1× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | **150.80** | **156.05** | 298.85 | 1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 32K) / 1× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) द्वारा अनुरक्षित।*
