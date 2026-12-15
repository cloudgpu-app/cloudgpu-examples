# Llama 3 और Llama 4 संपूर्ण परिवार VRAM और GPU डिप्लॉयमेंट गाइड (1B–405B और MoE Scout/Maverick, 2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM गाइड](./MOE-VRAM-GUIDE.hi.md) | [मल्टी-GPU गाइड](./MULTI-GPU-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) हैं। **Meta Llama 3 और Llama 4** श्रृंखला में **Dense मॉडल (Llama 3.2 1B/3B, Llama 3.1 8B/405B, Llama 3.3 70B)** और **Mixture-of-Experts (MoE) मॉडल** (`Llama 4 Scout 17B×16E` कुल 109B पैरामीटर और `Llama 4 Maverick 17B×128E` कुल 400B पैरामीटर) शामिल हैं। चूँकि MoE इन्फ़रेंस में भी **सभी कुल पैरामीटर** VRAM में लोड होते हैं, इसलिए GPU चयन सक्रिय पैरामीटर के बजाय कुल पैरामीटर संख्या के आधार पर किया जाता है।

नीचे दिए गए सभी आंकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV कैश + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. Llama 3 और Llama 4 VRAM मैट्रिक्स (8K और 32K कॉन्टेक्स्ट)

| मॉडल | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | अनुशंसित GPU कॉन्फ़िगरेशन | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Llama 3.2 1B Instruct** | **1.90** | **2.65** | 2.55 | 3.30 | 3.85 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-1b](https://cloudgpu.app/vram/llama-3-2-1b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.2 3B Instruct** | **3.56** | **6.19** | 5.25 | 7.87 | 8.62 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) / 1× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 32K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | 231.40 | 1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E MoE)** | **212.50** | **217.00** | **422.50** | **427.00** | 842.50 | 2× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **217.56** | **229.38** | **430.19** | **442.00** | 855.44 | 2× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) द्वारा अनुरक्षित।*
