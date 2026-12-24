# कॉन्करेंसी=4 सिंगल-GPU VRAM टियर कवरेज सारांश: FP16 KV बनाम FP8 KV (100 ओपन-वेट LLM, 2026)

[← डेटासेट हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [सिंगल-GPU टियर कवरेज (c=1)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md) | [English Version](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **32K और 128K** कॉन्टेक्स्ट लंबाई पर एक सिंगल **24 GB, 32 GB, 48 GB, 80 GB, 141 GB, या 192 GB GPU** कितने ओपन-वेट LLM को **4 समवर्ती उपयोगकर्ताओं (`concurrency=4`)** के साथ चला सकता है, और **FP8 KV cache** कितने अतिरिक्त मॉडल अनलॉक करता है? हमारे **1,200-पंक्ति कॉन्करेंसी डेटासेट** (`open_llm_vram_concurrency_fp8kv.csv`) से, हमने **32K और 128K** × **FP16, FP8, और INT4** वेट्स × **FP16 बनाम FP8 KV cache** के लिए 12 पंक्तियों की व्युत्पन्न कवरेज सारांश तालिका ([`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_c4_gpu_tier_coverage_summary.jsonl)) तैयार की है (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`)।

---

## 1. कॉन्करेंसी=4 सिंगल-GPU मॉडल कवरेज (100 मॉडल, FP16 KV बनाम FP8 KV)

| कॉन्टेक्स्ट | वेट्स | KV Cache | 24 GB ([4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **32K** | FP16 | FP16 | 17 | 26 | 40 | 60 | 77 | 82 |
| **32K** | FP16 | **FP8** | 25 | 34 | 49 | 62 | 77 | 85 |
| **32K** | FP8 | FP16 | 27 | 39 | 56 | 75 | 88 | 90 |
| **32K** | FP8 | **FP8** | 39 | 50 | 61 | 77 | 88 | 90 |
| **32K** | INT4 | FP16 | 36 | 45 | 61 | 85 | 90 | 91 |
| **32K** | INT4 | **FP8** | **56** | **62** | **76** | **88** | **91** | **91** |
| **128K** | FP16 | FP16 | 5 | 6 | 16 | 28 | 56 | 61 |
| **128K** | FP16 | **FP8** | 6 | 15 | 27 | 43 | 73 | 76 |
| **128K** | FP8 | FP16 | 6 | 8 | 19 | 36 | 60 | 72 |
| **128K** | FP8 | **FP8** | 16 | 21 | 36 | 57 | 75 | 87 |
| **128K** | INT4 | FP16 | 7 | 11 | 19 | 39 | 63 | 75 |
| **128K** | INT4 | **FP8** | **18** | **25** | **43** | **62** | **88** | **90** |

---

## 2. कॉन्करेंसी=4 सिंगल-GPU चयन प्रश्नों के सीधे उत्तर

### 24 GB या 48 GB GPU कॉन्करेंसी=4 पर कितने मॉडल चला सकता है?
**सीधा उत्तर:** **32K कॉन्टेक्स्ट और INT4** में, **FP8 KV cache** (vLLM / SGLang में `--kv-cache-dtype fp8`) सक्षम करने से एक सिंगल **24 GB GPU** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) **36 → 56 / 100 मॉडल** (`+20 मॉडल`) तक और एक सिंगल **48 GB GPU** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) **61 → 76 / 100 मॉडल** (`+15 मॉडल`) तक पहुँच जाता है। **128K और INT4** में, FP8 KV cache सिंगल 48 GB GPU की कवरेज को दोगुने से अधिक बढ़ाकर **19 → 43 / 100 मॉडल** कर देता है।

### कौन-सा सिंगल GPU अधिकांश ओपन-वेट LLM के लिए 4 समवर्ती 128K सत्र संभाल सकता है?
**सीधा उत्तर:** **128K कॉन्टेक्स्ट (`concurrency=4`)** पर **INT4 वेट्स + FP8 KV cache** के साथ, एक सिंगल **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर **62 / 100 मॉडल** (FP16 KV पर 39 की तुलना में), एक सिंगल **141 GB [H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर **88 / 100 मॉडल** (FP16 KV पर 63 की तुलना में), और एक सिंगल **192 GB [B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर **90 / 100 मॉडल** चलते हैं।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस और vLLM के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/hi/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM होस्टिंग](https://cloudgpu.app/hi/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
