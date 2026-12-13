# कोडिंग LLM VRAM गाइड: Qwen3-Coder, Qwen2.5-Coder, Devstral, Codestral और DeepSeek-Coder (2026)

[← README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [English](./CODING-LLM-VRAM-GUIDE.md) | [简体中文](./CODING-LLM-VRAM-GUIDE.zh.md) | [日本語](./CODING-LLM-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./CODING-LLM-VRAM-GUIDE.id.md) | [العربية](./CODING-LLM-VRAM-GUIDE.ar.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [सिंगल-GPU चयन (हिन्दी)](./GPU-TIER-SELECTION-GUIDE.hi.md) | [KV Cache / FP8 KV (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। रिपॉज़िटरी-स्तरीय कोडिंग सहायक, मल्टी-फ़ाइल रिफ़ैक्टरिंग, और एजेंटिक कोडिंग टूल (जैसे IDE कोपायलट और CLI कोडिंग एजेंट) नियमित रूप से **32K–128K कॉन्टेक्स्ट टोकन** का उपयोग करते हैं। केवल 8K कॉन्टेक्स्ट के लिए GPU VRAM का आकार तय करने पर कोडबेस इंडेक्स होते ही अक्सर OOM त्रुटि आ जाती है।

नीचे दिए गए सभी मान सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से लिए गए हैं, और उसी सटीक फ़ॉर्मूले से गणना किए गए हैं जिसका उपयोग [CloudGPU GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`) करता है।

---

## 1. 10 ओपन-वेट कोडिंग LLM: 8K / 32K / 128K VRAM आवश्यकताएँ (Concurrency = 1)

| कोडिंग मॉडल | पैरामीटर | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 128K INT4 (GB) | समर्पित VRAM पेज |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-480B-A35B (MoE)** | 480.0B | 254.94 | 506.94 | 1010.94 | 260.75 | 512.75 | 284.00 | [/vram/qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b) |
| **CodeLlama 34B** | 33.7B | 20.19 | 37.89 | 73.27 | 24.69 | 42.39 | 42.69 | [/vram/codellama-34b](https://cloudgpu.app/vram/codellama-34b) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | 20.22 | 37.44 | 71.88 | 26.22 | 43.44 | 50.22 | [/vram/qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b) |
| **Qwen3-Coder-30B-A3B (MoE)** | 30.5B | 17.76 | 33.77 | 65.80 | 20.01 | 36.02 | 29.01 | [/vram/qwen3-coder-30b-a3b](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) |
| **Devstral Small 24B** | 24.0B | 14.85 | 27.45 | 52.65 | 18.60 | 31.20 | 33.60 | [/vram/devstral-small-24b](https://cloudgpu.app/vram/devstral-small-24b) |
| **Codestral 22B v0.1** | 22.2B | 14.40 | 26.06 | 49.37 | 19.66 | 31.31 | 40.66 | [/vram/codestral-22b](https://cloudgpu.app/vram/codestral-22b) |
| **StarCoder2 15B** | 15.95B | 10.00 | 18.37 | 35.12 | 11.87 | 20.25 | 19.37 | [/vram/starcoder2-15b](https://cloudgpu.app/vram/starcoder2-15b) |
| **DeepSeek Coder V2 Lite (16B MoE)** | 15.7B | 9.48 | 17.72 | 34.21 | 10.19 | 18.43 | 13.04 | [/vram/deepseek-coder-v2-lite](https://cloudgpu.app/vram/deepseek-coder-v2-lite) |
| **Qwen 2.5 Coder 14B Instruct** | 14.7B | 10.22 | 17.93 | 33.37 | 14.72 | 22.43 | 32.72 | [/vram/qwen2-5-coder-14b](https://cloudgpu.app/vram/qwen2-5-coder-14b) |
| **Qwen 2.5 Coder 7B Instruct** | 7.6B | 5.43 | 9.42 | 17.40 | 6.74 | 10.73 | 11.99 | [/vram/qwen2-5-coder-7b](https://cloudgpu.app/vram/qwen2-5-coder-7b) |

---

## 2. कोडिंग LLM VRAM पर आम प्रश्नों के सीधे उत्तर

### 32K–128K कोडिंग कॉन्टेक्स्ट के लिए Qwen2.5-Coder-32B और Qwen3-Coder-30B-A3B को कितना VRAM चाहिए?
**सीधा उत्तर:**
- **Qwen3-Coder-30B-A3B (MoE):** **32K INT4** पर **20.01 GB** (एक **24 GB [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट) और **128K INT4** पर **29.01 GB** (एक **32 GB [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट) लेता है। **32K पर INT8/FP8** में इसे **36.02 GB** चाहिए (एक **48 GB [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट)।
- **Qwen2.5-Coder-32B-Instruct:** **8K INT4** पर **20.22 GB** (24 GB GPU), **32K INT4** पर **26.22 GB** (32 GB RTX 5090 या 48 GB L40S), **32K INT8** पर **43.44 GB** (48 GB L40S), और **128K INT4** पर **50.22 GB** (80 GB [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) लेता है।

### कौन से कोडिंग मॉडल एक 24 GB GPU पर 128K कॉन्टेक्स्ट में चल सकते हैं?
**सीधा उत्तर:** हमारे 100-मॉडल डेटासेट में तीन कोडिंग मॉडल पूर्ण **128K कॉन्टेक्स्ट (INT4, concurrency = 1)** पर एक **24 GB GPU** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) में फिट होते हैं:
- **Qwen 2.5 Coder 7B Instruct:** **11.99 GB**
- **DeepSeek Coder V2 Lite (16B MoE, MLA):** **13.04 GB** (MLA 128K KV cache को लगभग ~3.5 GB तक संपीड़ित करता है)
- **StarCoder2 15B:** **19.37 GB**

24 GB GPU पर **32K कॉन्टेक्स्ट (INT4)** के लिए आप **Devstral Small 24B** (**18.60 GB**), **Codestral 22B** (**19.66 GB**), और **Qwen3-Coder-30B-A3B** (**20.01 GB**) भी चला सकते हैं।

### Qwen3-Coder-480B-A35B (MoE) के लिए कौन सा GPU सेटअप चाहिए?
**सीधा उत्तर:** **Qwen3-Coder-480B-A35B** को **INT4** में **254.94 GB** (8K), **260.75 GB** (32K), या **284.00 GB** (128K) चाहिए। यह **4× H100 (320 GB)**, **2× B200 (384 GB)**, या **8× RTX 4090 48GB (384 GB)** पर फिट होता है। **INT8/FP8** में इसे **506.94–512.75 GB** चाहिए (**8× A100/H100 80GB** या **4× H200** पर फिट)।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस और vLLM के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [vLLM होस्टिंग](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [GPU रेंटल (हिन्दी)](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
