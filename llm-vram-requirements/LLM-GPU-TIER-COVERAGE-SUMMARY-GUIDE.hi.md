# सिंगल-GPU VRAM टियर कवरेज सारांश: 24 GB से 192 GB (100 ओपन-वेट LLM, 2026)

[← डेटासेट हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [कॉन्टेक्स्ट VRAM वृद्धि (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.hi.md) | [English Version](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। एक सिंगल **24 GB, 32 GB, 48 GB, 80 GB, 141 GB, या 192 GB GPU** पर कितने ओपन-वेट LLM चलते हैं, और प्रत्येक GPU टियर अधिकतम कितने पैरामीटर वाला मॉडल चला सकता है? हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से, हमने **8K, 32K, और 128K** कॉन्टेक्स्ट लंबाई × **FP16, FP8, और INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) के लिए 9 पंक्तियों की व्युत्पन्न कवरेज सारांश तालिका ([`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_gpu_tier_coverage_summary.jsonl)) तैयार की है।

---

## 1. 6 VRAM टियर में सिंगल-GPU मॉडल कवरेज (100 मॉडल, कॉन्करेंसी = 1)

| कॉन्टेक्स्ट | प्रेसिशन | 24 GB ([4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 38 (अधि. 10.3B) | 42 (अधि. 14.0B) | 54 (अधि. 21.0B) | 75 (अधि. 34.8B) | 77 (अधि. 46.7B) | 85 (अधि. 78.0B) |
| **8K** | **FP8** | 54 (अधि. 21.0B) | 59 (अधि. 24.0B) | 76 (अधि. 41.9B) | 83 (अधि. 72.7B) | 89 (अधि. 123.0B) | 90 (अधि. 141.0B) |
| **8K** | **INT4** | **76** (अधि. 41.9B) | **77** (अधि. 46.7B) | **85** (अधि. 78.0B) | **90** (अधि. 141.0B) | **91** (अधि. 235.0B) | **92** (अधि. 355.0B) |
| **32K** | **FP16** | 35 (अधि. 9.4B) | 38 (अधि. 12.2B) | 52 (अधि. 21.0B) | 73 (अधि. 33.7B) | 77 (अधि. 46.7B) | 85 (अधि. 78.0B) |
| **32K** | **FP8** | 49 (अधि. 15.9B) | 58 (अधि. 24.0B) | 75 (अधि. 34.8B) | 77 (अधि. 46.7B) | 88 (अधि. 116.8B) | 90 (अधि. 141.0B) |
| **32K** | **INT4** | **61** (अधि. 32.0B) | **76** (अधि. 46.7B) | **77** (अधि. 46.7B) | **89** (अधि. 123.0B) | **91** (अधि. 235.0B) | **91** (अधि. 235.0B) |
| **128K** | **FP16** | 17 (अधि. 8.0B) | 26 (अधि. 9.4B) | 40 (अधि. 15.9B) | 60 (अधि. 32.0B) | 77 (अधि. 46.7B) | 82 (अधि. 70.6B) |
| **128K** | **FP8** | 27 (अधि. 15.7B) | 39 (अधि. 21.0B) | 56 (अधि. 32.0B) | 75 (अधि. 46.7B) | 88 (अधि. 116.8B) | 90 (अधि. 141.0B) |
| **128K** | **INT4** | **36** (अधि. 21.0B) | **45** (अधि. 32.0B) | **61** (अधि. 46.7B) | **85** (अधि. 116.8B) | **90** (अधि. 141.0B) | **91** (अधि. 235.0B) |

---

## 2. सिंगल-GPU चयन प्रश्नों के सीधे उत्तर

### 24 GB बनाम 32 GB बनाम 48 GB GPU पर कितने ओपन-वेट LLM चलते हैं?
**सीधा उत्तर:** **32K कॉन्टेक्स्ट और INT4** (`concurrency=1`) में, एक **24 GB GPU** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर **61 / 100** मॉडल (`32.0B` तक) चलते हैं, **32 GB** ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर **76 / 100** मॉडल (`46.7B` तक) चलते हैं, और **48 GB GPU** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) 32K पर **77 / 100** तथा 8K पर **85 / 100** मॉडल (`78.0B` तक, जिसमें INT4 में 70B-क्लास मॉडल शामिल हैं) कवर करता है।

### आपको 80 GB, 141 GB या 192 GB डेटासेंटर GPU की आवश्यकता कब होती है?
**सीधा उत्तर:** एक सिंगल **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) 8K INT4 पर **90 / 100** मॉडल और **128K INT4** पर भी **85 / 100** मॉडल (`116.8B` तक) चलाता है। **141 GB** ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) या **192 GB** ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर जाने से INT4 में `235B`–`355B` MoE मॉडल और **FP16** में `70B+` मॉडल (B200 पर 8K/32K में `78.0B` तक और 128K में `70.6B` तक) सिंगल GPU पर चलाए जा सकते हैं।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस और vLLM के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/hi/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM होस्टिंग](https://cloudgpu.app/hi/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
