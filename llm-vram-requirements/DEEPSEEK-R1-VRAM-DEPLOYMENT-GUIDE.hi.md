# DeepSeek-R1 संपूर्ण परिवार VRAM और GPU डिप्लॉयमेंट गाइड (1.5B–671B, 2026)

[← हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [रीज़निंग LLM VRAM गाइड](./REASONING-LLM-VRAM-GUIDE.hi.md) | [प्रमुख मॉडल VRAM तुलना](./FLAGSHIP-LLM-VRAM-COMPARISON.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **DeepSeek-R1** परिवार **1.5B** से लेकर **671B MoE** (`DeepSeek-R1` और `DeepSeek-R1-0528`) तक फैला हुआ है। 671B प्रमुख मॉडल **Multi-head Latent Attention (MLA)** का उपयोग करता है, जिससे 32K कॉन्टेक्स्ट पर KV cache 8K की तुलना में केवल ~1.6 GB बढ़ता है, जबकि डेंस Distill वेरिएंट (7B–70B) GQA का उपयोग करते हैं और सिंगल कंज्यूमर या डेटा-सेंटर GPU पर चल सकते हैं।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) से लिए गए हैं।

---

## 1. DeepSeek-R1 और Distill सीरीज़ VRAM मैट्रिक्स (8K और 32K कॉन्टेक्स्ट)

| मॉडल | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | अनुशंसित GPU कॉन्फ़िगरेशन | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **DeepSeek-R1-Distill-Qwen-1.5B** | **2.01** | **2.66** | 2.79 | 3.45 | 4.37 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-1-5b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-1-5b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-7B** | **5.43** | **6.74** | 9.42 | 10.73 | 17.40 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-8B** | **6.20** | **9.20** | 10.40 | 13.40 | 18.80 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | 18.04 | 22.54 | 33.58 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 1× 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4 8K) / 1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8 8K) | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 / R1-0528 (671B MoE)** | **353.81** | **355.42** | **706.09** | **707.69** | 1410.64 | 8× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 8× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. कैलकुलेटर और डिप्लॉयमेंट लिंक

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
