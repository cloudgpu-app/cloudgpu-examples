# MoE (Mixture-of-Experts) मॉडल VRAM गाइड और "एक्टिव पैरामीटर" मिथक (2026)

[← हिन्दी डेटासेट कार्ड पर वापस जाएँ](./README.hi.md) | [English Version](./MOE-VRAM-GUIDE.md) | [इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। MoE (*Mixture-of-Experts*) ओपन-वेट LLM डिप्लॉय करते समय सबसे आम गलती **कुल पैरामीटर** (*Total Parameters*) के बजाय **एक्टिव पैरामीटर** (*Active Parameters*) से VRAM गिन लेना है।

**मुख्य निष्कर्ष:** **एक्टिव पैरामीटर कंप्यूट और जनरेशन स्पीड तय करते हैं, जबकि कुल पैरामीटर GPU VRAM खपत तय करते हैं।** चूँकि राउटर किसी भी टोकन को किसी भी एक्सपर्ट के पास भेज सकता है, फुल-स्पीड GPU इंफरेंस के लिए **सभी एक्सपर्ट वेट्स का VRAM में रहना आवश्यक है**।

नीचे दिए गए सभी आँकड़े सीधे **100 ओपन-वेट LLM डेटासेट** (`open_llm_vram_dataset.csv`, `32K` कॉन्टेक्स्ट, `concurrency = 1`, FP16 KV Cache) से लिए गए हैं और [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) के समान फ़ॉर्मूले पर आधारित हैं।

---

## 1. 12 प्रमुख MoE ओपन-वेट मॉडलों का 32K कॉन्टेक्स्ट VRAM मैट्रिक्स (Concurrency = 1)

| MoE मॉडल | कुल पैरामीटर | KV आर्किटेक्चर | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / Q4 (GB) | INT4 @ 32K अनुशंसित GPU | मॉडल VRAM पेज |
|---|---:|---|---:|---:|---:|---|---|
| **Kimi K2 (1T MoE)** | 1000.0B | MLA | 2,103.14 | 1,053.14 | **528.14** | 4× B200 (768 GB) / 8× H100 (640 GB) | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |
| **DeepSeek-R1 (671B MoE)** | 671.0B | MLA | 1,412.24 | 707.69 | **355.42** | 2× B200 (384 GB) / 8× RTX 4090 48GB (384 GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 4 Maverick (17B×128E)** | 400.0B | GQA | 847.00 | 427.00 | **217.00** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **GLM-4.5 (355B MoE)** | 355.0B | GQA | 758.00 | 385.25 | **198.88** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | GQA | 500.38 | 253.62 | **130.25** | 1× H200 (141 GB) / 2× H100 (160 GB) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mixtral 8x22B Instruct** | 141.0B | GQA | 304.10 | 156.05 | **82.03** | 1× H200 (141 GB) / 2× L40S (96 GB) | [/vram/mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | GQA | 248.53 | 125.89 | **64.57** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 4 Scout (17B×16E)** | 109.0B | GQA | 235.90 | 121.45 | **64.22** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **GLM-4.5-Air (106B MoE)** | 106.0B | GQA | 229.35 | 118.05 | **62.40** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/glm-4-5-air](https://cloudgpu.app/vram/glm-4-5-air) |
| **Mixtral 8x7B Instruct** | 46.7B | GQA | 103.07 | 54.04 | **29.52** | 1× RTX 5090 (32 GB) / 1× L40S (48 GB) | [/vram/mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | GQA | 68.05 | 36.02 | **20.01** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **gpt-oss-20b (MoE)** | 21.0B | GQA | 46.60 | 24.55 | **13.53** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |

---

## 2. MoE VRAM से जुड़े सामान्य प्रश्नों के सीधे उत्तर

### Qwen3-30B-A3B केवल 3B पैरामीटर सक्रिय करता है, फिर भी INT4 में 20.01 GB VRAM क्यों चाहिए?
क्योंकि सभी **30.5B कुल पैरामीटर** VRAM में लोड रहने चाहिए: `15.25 GB` वेट्स + `3.00 GB` KV Cache + `1.76 GB` ओवरहेड = **20.01 GB** (एक [RTX 4090 24 GB](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) में फ़िट)।

### क्या Qwen3-235B-A22B सिंगल GPU पर चल सकता है?
हाँ। **INT4 @ 32K** पर कुल VRAM **130.25 GB** है, जो एक **141 GB H200** या **192 GB B200**, या **2× H100 (160 GB)** में फ़िट हो जाता है।

### DeepSeek-R1 (671B) का 32K पर KV Cache केवल 2.14 GB क्यों है?
DeepSeek-R1 में **MLA (*Multi-Head Latent Attention*)** का उपयोग होता है जो KV Cache को संपीड़ित करता है, लेकिन मुख्य VRAM वेट्स लेते हैं: **355.42 GB** (INT4), **707.69 GB** (FP8), और **1,412.24 GB** (FP16)।

---

## 3. CloudGPU पर मूल्य और उपलब्धता

CloudGPU **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** प्रदान करता है। नवीनतम मूल्य [/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और रियल-टाइम GPU उपलब्धता [/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें।

*रखरखाव: **CloudGPU टीम** (`https://cloudgpu.app`)।*
