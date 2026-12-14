# मल्टी-यूज़र कॉन्करेंसी और बैच साइज़ ओपन-वेट LLM VRAM स्केलिंग गाइड (2026)

[← हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV गाइड](./KV-CACHE-VRAM-GUIDE.hi.md) | [OOM समाधान गाइड](./VRAM-OOM-TROUBLESHOOTING-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। जैसे-जैसे इन्फ़रेंस कॉन्करेंसी बढ़ती है, मॉडल वेट्स स्थिर रहते हैं, जबकि **KV cache मेमोरी `कॉन्करेंसी × कॉन्टेक्स्ट लंबाई` के अनुपात में रैखिक रूप से बढ़ती है**। 32K कॉन्टेक्स्ट पर 1 यूज़र से **4 समवर्ती यूज़र (concurrency = 4)** पर जाने पर, **FP8 KV cache** (`--kv-cache-dtype fp8`) सक्षम किए बिना कई प्रमुख मॉडल सिंगल GPU की VRAM सीमा पार कर जाते हैं।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल सिंगल-यूज़र डेटासेट** (`open_llm_vram_dataset.csv`) और **1,200-पंक्ति concurrency=4 FP16/FP8 KV डेटासेट** (`open_llm_vram_concurrency_fp8kv.csv`) से पुनरुत्पादनीय सूत्र `Total VRAM = Weights + (KV Cache × Concurrency) + 1.0 GB + 5% × Weights` के आधार पर निकाले गए हैं।

---

## 1. Concurrency = 1 बनाम Concurrency = 4 तुलना (FP8 वेट्स, 32K कॉन्टेक्स्ट)

| मॉडल | c=1 कुल VRAM (GB) | c=4 FP16 KV (GB) | c=4 FP8 KV (GB) | FP8 KV से बचत | c=4 FP8 KV पर अनलॉक GPU टियर | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 13.43 | 25.43 (KV: 16.0) | **17.43** (KV: 8.0) | **8.00 GB** | **1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 21.54 | 36.54 (KV: 20.0) | **26.54** (KV: 10.0) | **10.00 GB** | **1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 45.27 | 91.77 (KV: 62.0) | **60.77** (KV: 31.0) | **31.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 43.44 | 67.44 (KV: 32.0) | **51.44** (KV: 16.0) | **16.00 GB** | **1× 80GB ([H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 85.13 | 115.13 (KV: 40.0) | **95.13** (KV: 20.0) | **20.00 GB** | **1× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** | 253.62 | 271.25 (KV: 23.5) | **259.50** (KV: 11.75) | **11.75 GB** | **2× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 2× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MLA)** | 707.69 | 714.13 (KV: 8.58) | **709.84** (KV: 4.29) | **4.29 GB** | **8× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) / 4× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4))** | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. प्रोडक्शन कॉन्करेंसी के लिए प्रमुख आर्किटेक्चर निष्कर्ष

- **FP8 KV cache कॉन्करेंसी दबाव को आधा कर देता है:** **Llama 3.1 8B**, **Qwen3-14B**, और **Gemma 3 27B** पर `concurrency=4, 32K` में FP16 KV से FP8 KV पर स्विच करने से प्रत्येक मॉडल उच्च GPU टियर में जाने के बजाय सिंगल **24 GB**, **32 GB**, या **80 GB** GPU में ही फिट हो जाता है।
- **128K कॉन्टेक्स्ट पर MLA बनाम GQA (`concurrency=4`, FP8 वेट्स):** **DeepSeek-R1** में MLA (Multi-head Latent Attention) होने से 4 यूज़र 128K पर FP16 KV cache केवल **34.31 GB** (`17.16 GB` FP8 KV के साथ) रहता है। इसके विपरीत, GQA आधारित डेंस मॉडल जैसे **Llama 3.3 70B** को 4× 128K पर **160.0 GB** FP16 KV (`80.0 GB` FP8 KV) और **Gemma 3 27B** को **248.0 GB** FP16 KV (`124.0 GB` FP8 KV) चाहिए।

---

## 3. कस्टम कॉन्करेंसी की गणना करें और डिप्लॉय करें

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
