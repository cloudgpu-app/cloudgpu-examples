# मल्टी-GPU क्लस्टर VRAM कवरेज सारांश गाइड (2× / 4× / 8×, 100 ओपन-वेट LLM, 2026)

[← हिन्दी डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [मल्टी-GPU गाइड (हिन्दी)](./MULTI-GPU-GUIDE.hi.md) | [8× H100 बनाम H200 बनाम B200 क्लस्टर (हिन्दी)](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। सिंगल GPU से **2×, 4×, या 8× GPU** पर स्केल करने पर कितने अतिरिक्त ओपन-वेट LLM मॉडल अनलॉक होते हैं? अपने **100 ओपन-वेट LLM मॉडल डेटासेट** (`open_llm_vram_dataset.csv`) से हमने 54-पंक्ति की व्युत्पन्न मल्टी-GPU सारांश तालिका ([`open_llm_vram_multi_gpu_summary.csv`](./open_llm_vram_multi_gpu_summary.csv) / [`.jsonl`](./open_llm_vram_multi_gpu_summary.jsonl)) तैयार की है, जो **32K कॉन्टेक्स्ट** पर मॉडल कवरेज, 1× GPU की तुलना में नए अनलॉक मॉडल, और माध्यिका VRAM हेडरूम को मापती है (`कुल VRAM = वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`, सिंगल-यूज़र, FP16 KV cache)।

---

## 1. INT4 / Q4 मल्टी-GPU कवरेज सारांश (32K कॉन्टेक्स्ट, 100 मॉडल)

| GPU प्रकार | क्लस्टर | कुल VRAM (GB) | 1× GPU फिट | क्लस्टर फिट | 1× की तुलना में अतिरिक्त | माध्यिका हेडरूम (GB) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 4090 (24 GB)** | **2×** | 48 | 61 | **77** | +16 | 35.60 |
| **RTX 4090 (24 GB)** | **4×** | 96 | 61 | **90** | +29 | 81.24 |
| **RTX 4090 (24 GB)** | **8×** | 192 | 61 | **91** | +30 | 177.23 |
| **RTX 5090 (32 GB)** | **2×** | 64 | 76 | **86** | +10 | 49.35 |
| **RTX 5090 (32 GB)** | **4×** | 128 | 76 | **90** | +14 | 113.24 |
| **RTX 5090 (32 GB)** | **8×** | 256 | 76 | **94** | +18 | 241.04 |
| **L40S / RTX 4090 48GB** | **2×** | 96 | 77 | **90** | +13 | 81.24 |
| **L40S / RTX 4090 48GB** | **4×** | 192 | 77 | **91** | +14 | 177.23 |
| **L40S / RTX 4090 48GB** | **8×** | 384 | 77 | **99** | +22 | 367.67 |
| **A100 / H100 (80 GB)** | **2×** | 160 | 89 | **91** | +2 | 145.23 |
| **A100 / H100 (80 GB)** | **4×** | 320 | 89 | **95** | +6 | 305.03 |
| **A100 / H100 (80 GB)** | **8×** | 640 | 89 | **100** | +11 | 623.11 |
| **H200 (141 GB)** | **2×** | 282 | 91 | **95** | +4 | 267.03 |
| **H200 (141 GB)** | **4×** | 564 | 91 | **100** | +9 | 547.11 |
| **H200 (141 GB)** | **8×** | 1,128 | 91 | **100** | +9 | 1,111.11 |
| **B200 (192 GB)** | **2×** | 384 | 91 | **99** | +8 | 367.67 |
| **B200 (192 GB)** | **4×** | 768 | 91 | **100** | +9 | 751.11 |
| **B200 (192 GB)** | **8×** | 1,536 | 91 | **100** | +9 | 1,519.11 |

---

## 2. 8× डेटासेंटर क्लस्टर की प्रेसिशन-वार तुलना (32K कॉन्टेक्स्ट)

| 8× क्लस्टर | कुल VRAM (GB) | FP16 / BF16 फिट | FP8 / INT8 फिट | INT4 / Q4 फिट |
|---|---:|---:|---:|---:|
| **8× A100 / H100 (80 GB)** | 640 | 91 / 100 | 95 / 100 | **100 / 100** |
| **8× H200 (141 GB)** | 1,128 | 95 / 100 | **100 / 100** | **100 / 100** |
| **8× B200 (192 GB)** | 1,536 | **99 / 100** | **100 / 100** | **100 / 100** |

---

## 3. मल्टी-GPU साइजिंग प्रश्नों के सीधे उत्तर

### 32K कॉन्टेक्स्ट पर सभी 100 ओपन-वेट LLM को फिट करने वाला सबसे छोटा मल्टी-GPU क्लस्टर कौन-सा है?
**सीधा उत्तर:** **INT4 / Q4** में **4× H200 (564 GB)**, **8× A100 / H100 (640 GB)**, या **4× B200 (768 GB)** **सभी 100 / 100 मॉडलों** (1T पैरामीटर Kimi K2 सहित) को फिट करते हैं। **FP8 / INT8** में **8× H200 (1,128 GB)** या **8× B200 (1,536 GB)** **सभी 100 / 100 मॉडलों** को कवर करते हैं। 80GB+ डेटासेंटर GPU के बिना, **8× L40S / RTX 4090 48GB (384 GB)** INT4 में **99 / 100 मॉडल** चला सकता है।

### 1× से 4× RTX 4090 या RTX 5090 पर स्केल करने से कितने अतिरिक्त मॉडल अनलॉक होते हैं?
**सीधा उत्तर:** 32K INT4 पर `1×` से **4× RTX 4090 (96 GB)** पर जाने से **+29 अतिरिक्त मॉडल** अनलॉक होते हैं (**61 → 90 मॉडल**, जिसमें सभी 70B-श्रेणी के मॉडल पर्याप्त KV हेडरूम के साथ शामिल हैं)। **4× RTX 5090 (128 GB)** भी **90 / 100 मॉडल** और **8× RTX 5090 (256 GB)** **94 / 100 मॉडल** कवर करता है।

---

## 4. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU रेंटल पेज:** [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*यह गाइड **CloudGPU टीम** (`https://cloudgpu.app`) द्वारा संचालित है।*
