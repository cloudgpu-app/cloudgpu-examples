# मॉडल परिवार के अनुसार ओपन-वेट LLM VRAM सारांश (100 मॉडल, 32K कॉन्टेक्स्ट, 2026)

[← डेटासेट README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [पैरामीटर आकार के अनुसार VRAM (हिन्दी)](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.hi.md) | [Dense बनाम MoE आर्किटेक्चर VRAM (हिन्दी)](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **32K कॉन्टेक्स्ट** पर प्रत्येक प्रमुख ओपन-वेट मॉडल परिवार को कितने GPU VRAM की आवश्यकता होती है? हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से, हमने 30 पंक्तियों की व्युत्पन्न मॉडल-परिवार सारांश तालिका ([`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) / [`.jsonl`](./open_llm_vram_model_family_summary.jsonl)) तैयार की है, जो **Qwen (24), DeepSeek (12), Llama (11), Mistral / Mixtral (11), Gemma (7), Phi (6), GLM (4), GPT-OSS (2), Kimi (1), और अन्य ओपन-वेट मॉडल (22)** को FP16, FP8 और INT4 प्रेसिशन में कवर करती है (`कुल VRAM = वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`, concurrency=1, FP16 KV cache)।

---

## 1. मॉडल परिवार के अनुसार INT4 / Q4 VRAM रेंज और सिंगल-GPU फिट (32K कॉन्टेक्स्ट)

| मॉडल परिवार | मॉडल संख्या | न्यूनतम VRAM (GB) | माध्यिका (Median) VRAM (GB) | अधिकतम VRAM (GB) | 24 GB में फिट | 48 GB में फिट | 80 GB में फिट |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** | 24 | 1.63 | 14.73 | 260.75 | **15** | **20** | **22** |
| **DeepSeek** | 12 | 2.66 | 20.49 | 355.42 | **6** | **7** | **8** |
| **Llama** | 11 | 2.65 | 48.06 | 229.38 | **4** | **5** | **9** |
| **Mistral / Mixtral** | 11 | 8.81 | 18.60 | 82.03 | **8** | **9** | **10** |
| **Gemma** | 7 | 2.34 | 16.33 | 30.88 | **5** | **7** | **7** |
| **Phi** | 6 | 7.02 | 14.96 | 27.00 | **5** | **6** | **6** |
| **GLM** | 4 | 7.19 | 41.05 | 198.88 | **2** | **2** | **3** |
| **GPT-OSS** | 2 | 13.53 | 39.05 | 64.57 | **1** | **1** | **2** |
| **Kimi** | 1 | 528.14 | 528.14 | 528.14 | 0 | 0 | 0 |
| **अन्य ओपन-वेट मॉडल** | 22 | 4.83 | 10.86 | 51.95 | **15** | **20** | **22** |

---

## 2. मॉडल-परिवार VRAM प्रश्नों के सीधे उत्तर

### 32K कॉन्टेक्स्ट और INT4 में कौन से ओपन-वेट मॉडल परिवार 100% एकल 48GB या 80GB GPU पर फिट होते हैं?
**सीधा उत्तर:** 32K कॉन्टेक्स्ट और INT4 प्रेसिशन में, **सभी 7 Gemma मॉडल** (अधिकतम `30.88 GB`) और **सभी 6 Phi मॉडल** (अधिकतम `27.00 GB`) एकल **48 GB GPU** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर फिट होते हैं। एकल **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर, **दोनों GPT-OSS मॉडल** (20B और 120B, अधिकतम `64.57 GB`) और **सभी 22 अन्य ओपन-वेट मॉडल** (अधिकतम `51.95 GB`) भी 100% फिट होते हैं।

### एकल 24GB GPU (RTX 4090 / RTX 3090) के लिए कौन से मॉडल परिवार सबसे अधिक विकल्प देते हैं?
**सीधा उत्तर:** **Qwen** (`15 / 24` मॉडल 32K INT4 में 24 GB पर फिट), **अन्य ओपन-वेट मॉडल** (`15 / 22`), **Mistral / Mixtral** (`8 / 11`), **DeepSeek** (`6 / 12`, मुख्यतः R1-Distill और Lite संस्करण), **Gemma** (`5 / 7`), और **Phi** (`5 / 6`)। DeepSeek, Qwen, Llama, GLM और Kimi के बड़े MoE मॉडल के लिए 80GB+ या मल्टी-GPU क्लस्टर की आवश्यकता होती है।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मॉडल परिवार विस्तृत गाइड (हिन्दी):** [DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.hi.md) · [Qwen3](./QWEN3-FAMILY-VRAM-GUIDE.hi.md) · [Llama 3 और 4](./LLAMA-3-AND-4-VRAM-GUIDE.hi.md) · [Gemma 3 और Mistral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.hi.md) · [GPT-OSS](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.hi.md) · [GLM-4.5 और Kimi K2](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.hi.md)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
