# विज़न-लैंग्वेज मॉडल (VLM) VRAM गाइड: Qwen2.5-VL, InternVL3, Gemma 3, Llama 4 और LLaVA (2026)

[← README (हिन्दी) पर वापस जाएँ](./README.hi.md) | [English](./VLM-VRAM-GUIDE.md) | [简体中文](./VLM-VRAM-GUIDE.zh.md) | [日本語](./VLM-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./VLM-VRAM-GUIDE.id.md) | [العربية](./VLM-VRAM-GUIDE.ar.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [सिंगल-GPU चयन (हिन्दी)](./GPU-TIER-SELECTION-GUIDE.hi.md) | [KV Cache / FP8 KV (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। मल्टीमॉडल विज़न-लैंग्वेज मॉडल (VLM) लैंग्वेज बैकबोन को विज़न एनकोडर के साथ जोड़ते हैं। चूँकि उच्च-रिज़ॉल्यूशन छवियाँ, मल्टी-पेज दस्तावेज़, और वीडियो फ़्रेम सैकड़ों या हज़ारों विज़ुअल टोकन में बदल जाते हैं, इसलिए प्रोडक्शन VLM कार्यभार के लिए **32K कॉन्टेक्स्ट** अक्सर 8K की तुलना में अधिक यथार्थवादी VRAM बेसलाइन होता है।

नीचे दिए गए सभी मान सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से लिए गए हैं, और उसी सटीक फ़ॉर्मूले से गणना किए गए हैं जिसका उपयोग [CloudGPU GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`) करता है।

---

## 1. 12 ओपन-वेट VLM की VRAM आवश्यकताएँ (8K और 32K कॉन्टेक्स्ट, Concurrency = 1)

| VLM मॉडल | पैरामीटर | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | समर्पित VRAM पेज |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama 4 Maverick (17B×128E)** | 400.0B | 212.50 | 422.50 | 842.50 | 217.00 | 427.00 | 847.00 | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **Llama 4 Scout (17B×16E)** | 109.0B | 59.73 | 116.95 | 231.40 | 64.22 | 121.45 | 235.90 | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **InternVL3 78B** | 78.0B | 44.45 | 85.40 | 167.30 | 51.95 | 92.90 | 174.80 | [/vram/internvl3-78b](https://cloudgpu.app/vram/internvl3-78b) |
| **Qwen2.5-VL 72B Instruct** | 73.4B | 42.04 | 80.57 | 157.64 | 49.54 | 88.07 | 165.14 | [/vram/qwen2-5-vl-72b](https://cloudgpu.app/vram/qwen2-5-vl-72b) |
| **LLaVA 1.6 34B** | 34.8B | 21.14 | 39.41 | 75.95 | 26.77 | 45.04 | 81.58 | [/vram/llava-1-6-34b](https://cloudgpu.app/vram/llava-1-6-34b) |
| **Qwen2.5-VL 32B Instruct** | 33.5B | 20.59 | 38.17 | 73.35 | 26.59 | 44.17 | 79.35 | [/vram/qwen2-5-vl-32b](https://cloudgpu.app/vram/qwen2-5-vl-32b) |
| **Gemma 3 27B IT** | 27.4B | 19.26 | 33.64 | 62.41 | 30.88 | 45.27 | 74.04 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Pixtral 12B** | 12.4B | 8.76 | 15.27 | 28.29 | 12.51 | 19.02 | 32.04 | [/vram/pixtral-12b](https://cloudgpu.app/vram/pixtral-12b) |
| **Gemma 3 12B** | 12.2B | 10.40 | 16.81 | 29.62 | 19.41 | 25.81 | 38.62 | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen2.5-VL 7B Instruct** | 8.3B | 5.79 | 10.15 | 18.87 | 7.11 | 11.46 | 20.18 | [/vram/qwen2-5-vl-7b](https://cloudgpu.app/vram/qwen2-5-vl-7b) |
| **InternVL3 8B** | 8.1B | 5.69 | 9.94 | 18.45 | 7.00 | 11.25 | 19.76 | [/vram/internvl3-8b](https://cloudgpu.app/vram/internvl3-8b) |
| **Gemma 3 4B** | 4.3B | 4.32 | 6.58 | 11.09 | 7.51 | 9.77 | 14.28 | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |

*नोट: इमेज प्री-प्रोसेसिंग बफ़र और विज़न-एनकोडर एक्टिवेशन लैंग्वेज बैकबोन वेट्स और KV cache के ऊपर एक छोटा रनटाइम मार्जिन जोड़ते हैं। vLLM या SGLang में मल्टी-इमेज या उच्च-रिज़ॉल्यूशन OCR बैच चलाते समय कम से कम 10–15% VRAM मार्जिन रखें या 32K कॉन्टेक्स्ट के अनुसार आकार चुनें।*

---

## 2. VLM VRAM पर आम प्रश्नों के सीधे उत्तर

### Qwen2.5-VL 72B या InternVL3 78B को कितना VRAM चाहिए?
**सीधा उत्तर:**
- **Qwen2.5-VL 72B Instruct (73.4B):** **INT4** में **42.04 GB** (8K) से **49.54 GB** (32K), **INT8/FP8** में **80.57–88.07 GB**, और **FP16** में **157.64–165.14 GB** चाहिए। 32K कॉन्टेक्स्ट पर सिंगल-GPU सर्विंग के लिए INT4 हेतु **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)), या INT8/FP8 हेतु **141 GB [H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** चुनें।
- **InternVL3 78B (78.0B):** **INT4** में **44.45 GB** (8K) से **51.95 GB** (32K), **INT8/FP8** में **85.40–92.90 GB**, और **FP16** में **167.30–174.80 GB** चाहिए।

### कौन से VLM एक 24 GB GPU (RTX 4090) बनाम 32 GB / 48 GB GPU पर फिट होते हैं?
**सीधा उत्तर:**
- **24 GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** **Qwen2.5-VL 7B** (20.18 GB) और **InternVL3 8B** (19.76 GB) को पूर्ण **FP16 में 32K** पर, **Pixtral 12B** को **INT8 में 32K** (19.02 GB) पर, और **Qwen2.5-VL 32B** (20.59 GB) / **Gemma 3 27B IT** (19.26 GB) को **INT4 में 8K** पर चलाता है।
- **32 GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** एक कार्ड पर पूर्ण **32K कॉन्टेक्स्ट में INT4** के साथ **Qwen2.5-VL 32B** (26.59 GB), **LLaVA 1.6 34B** (26.77 GB), और **Gemma 3 27B IT** (30.88 GB) को अनलॉक करता है।
- **48 GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** **Qwen2.5-VL 32B** (44.17 GB), **LLaVA 1.6 34B** (45.04 GB), और **Gemma 3 27B IT** (45.27 GB) को **INT8/FP8 में 32K** पर, या **Qwen2.5-VL 72B** (42.04 GB) को **INT4 में 8K** पर चलाता है।

### क्या Llama 4 Scout (109B) एक ही GPU पर चल सकता है?
**सीधा उत्तर:** हाँ। **Llama 4 Scout (109B MoE)** को **INT4** में **59.73 GB** (8K) से **64.22 GB** (32K) चाहिए, जो एक **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) या [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर फिट होता है। **INT8/FP8** में इसे **116.95–121.45 GB** चाहिए, जो एक **141 GB [H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर फिट होता है।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [GPU रेंटल (हिन्दी)](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
