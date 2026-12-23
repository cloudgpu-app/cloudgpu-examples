# ओपन-वेट LLM कॉन्टेक्स्ट लंबाई के अनुसार VRAM वृद्धि सारांश: 8K बनाम 32K बनाम 128K (100 मॉडल, 2026)

[← डेटासेट हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache स्केलिंग (GQA बनाम MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.hi.md) | [English Version](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। ओपन-वेट LLM के लिए कॉन्टेक्स्ट लंबाई को **8K (`8,192`) → 32K (`32,768`) → 128K (`131,072`)** टोकन तक बढ़ाने पर कितना अतिरिक्त GPU VRAM जुड़ता है, और कितने मॉडल सिंगल 24 GB, 48 GB या 80 GB GPU की सीमा से बाहर हो जाते हैं? हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से, हमने **सभी 100 मॉडलों** और 4 पैरामीटर आकार श्रेणियों (`<=8B`, `9B-35B`, `36B-100B`, `>100B`) × **FP16, FP8, और INT4** (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) के लिए 15 पंक्तियों की व्युत्पन्न सारांश तालिका ([`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) / [`.jsonl`](./open_llm_vram_context_growth_summary.jsonl)) तैयार की है।

---

## 1. 8K → 32K → 128K VRAM वृद्धि सारांश (INT4 / Q4, कॉन्करेंसी = 1)

| पैरामीटर श्रेणी | मॉडल | माध्यिका 8K (GB) | माध्यिका 32K (GB) | माध्यिका 128K (GB) | माध्यिका +Δ 8K→32K | माध्यिका +Δ 8K→128K | 24 GB फ़िट (8K→32K→128K) | 48 GB फ़िट (8K→32K→128K) | 80 GB फ़िट (8K→32K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **सभी 100 मॉडल** | 100 | **10.34** | **16.89** | **33.60** | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 61 → 36** | **85 → 77 → 61** | **90 → 89 → 85** |
| **≤ 8B** | 28 | **4.12** | **6.72** | **15.34** | +2.53 GB (+48.8%) | +12.66 GB (+243.8%) | **28 → 28 → 25** | **28 → 28 → 26** | **28 → 28 → 28** |
| **9B – 35B** | 47 | **12.40** | **17.45** | **33.60** | +4.50 GB (+30.1%) | +22.50 GB (+150.7%) | **47 → 33 → 11** | **47 → 47 → 33** | **47 → 47 → 46** |
| **36B – 100B** | 10 | **40.56** | **48.06** | **78.06** | +7.50 GB (+18.2%) | +37.50 GB (+91.2%) | **1 → 0 → 0** | **10 → 2 → 2** | **10 → 10 → 9** |
| **> 100B** | 15 | **212.50** | **217.00** | **235.00** | +4.41 GB (+2.7%) | +22.04 GB (+13.4%) | 0 → 0 → 0 | 0 → 0 → 0 | **5 → 4 → 2** |

---

## 2. सभी 100 मॉडलों में प्रेसिशन तुलना (8K → 32K → 128K)

| प्रेसिशन | माध्यिका 8K (GB) | माध्यिका 32K (GB) | माध्यिका 128K (GB) | माध्यिका वृद्धि 8K→32K | माध्यिका वृद्धि 8K→128K | 24 GB फ़िट (8K→128K) | 48 GB फ़िट (8K→128K) | 80 GB फ़िट (8K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 34.66 | 38.37 | 64.56 | +3.75 GB (+8.3%) | +18.75 GB (+41.7%) | 38 → 17 | 54 → 40 | 75 → 60 |
| **FP8 / INT8 (8-bit)** | 18.20 | 24.61 | 45.02 | +3.75 GB (+16.0%) | +18.75 GB (+80.1%) | 54 → 27 | 76 → 56 | 83 → 75 |
| **INT4 / AWQ / GPTQ / Q4** | 10.34 | 16.89 | 33.60 | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 36** | **85 → 61** | **90 → 85** |

---

## 3. कॉन्टेक्स्ट लंबाई VRAM स्केलिंग प्रश्नों के सीधे उत्तर

### 8K से 32K या 128K कॉन्टेक्स्ट पर जाने के लिए कितना अतिरिक्त VRAM चाहिए?
**सीधा उत्तर:** FP16 KV cache (concurrency=1) के साथ सभी 100 ओपन-वेट मॉडलों में, कॉन्टेक्स्ट को **8K से 32K** तक बढ़ाने पर माध्यिका **+3.75 GB** (`INT4` में `+29.4%`, `FP8` में `+16.0%`, `FP16` में `+8.3%`) जुड़ता है, जबकि **8K से 128K** तक बढ़ाने पर माध्यिका **+18.75 GB** (`INT4` में `+147.0%`, `FP8` में `+80.1%`, `FP16` में `+41.7%`) जुड़ता है। चूँकि KV cache वेट क्वांटाइज़ेशन से स्वतंत्र होकर कॉन्टेक्स्ट लंबाई के साथ रैखिक रूप से बढ़ता है, छोटे INT4 मॉडलों में सबसे बड़ी सापेक्ष VRAM वृद्धि देखी जाती है (128K पर `≤8B` मॉडलों के लिए माध्यिका `+243.8%`)।

### 128K कॉन्टेक्स्ट सिंगल-GPU मॉडल संगतता को कितना कम करता है?
**सीधा उत्तर:** INT4 (concurrency=1) में, एक **24 GB GPU** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) 8K पर **76 / 100** मॉडलों से घटकर 32K पर **61** और 128K पर **36** पर आ जाता है—यानी **40 मॉडल कम** हो जाते हैं (मुख्यतः `9B–35B` श्रेणी में, जो `47 → 11` हो जाती है)। एक **48 GB GPU** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) **85 → 61** तक घटता है, जबकि एक **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) 128K कॉन्टेक्स्ट पर भी **85 / 100** मॉडलों को चला सकता है।

---

## 4. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
