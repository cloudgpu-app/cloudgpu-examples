# 128K लॉन्ग-कॉन्टेक्स्ट ओपन-वेट LLM VRAM सारांश (100 मॉडल, 2026)

[← डेटासेट हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache स्केलिंग (GQA बनाम MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.hi.md) | [English Version](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **128K लॉन्ग-कॉन्टेक्स्ट (`131,072` टोकन, concurrency=1, FP16 KV cache)** पर ओपन-वेट LLM को कितने GPU VRAM की आवश्यकता होती है, और उस मेमोरी का कितना हिस्सा KV cache लेता है? हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से, हमने **सभी 100 मॉडलों** और 4 पैरामीटर श्रेणियों (`<=8B`, `9B-35B`, `36B-100B`, `>100B`) × **FP16, FP8, और INT4** के लिए 15 पंक्तियों की व्युत्पन्न 128K लॉन्ग-कॉन्टेक्स्ट सारांश तालिका ([`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) / [`.jsonl`](./open_llm_vram_128k_long_context_summary.jsonl)) तैयार की है (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`)।

---

## 1. 128K लॉन्ग-कॉन्टेक्स्ट कुल VRAM और KV Cache हिस्सा (INT4 / Q4, कॉन्करेंसी = 1)

| पैरामीटर श्रेणी | मॉडल | माध्यिका कुल VRAM (GB) | माध्यिका KV Cache (GB) | माध्यिका KV हिस्सा (%) | 24 GB फ़िट | 48 GB फ़िट | 80 GB फ़िट | 141 GB (H200) फ़िट | 192 GB (B200) फ़िट |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **सभी 100 मॉडल** | 100 | **33.60** | 20.00 | **63.5%** | **36** | **61** | **85** | **90** | **91** |
| **≤ 8B** | 28 | **15.34** | 13.50 | **75.7%** | **25** | **26** | **28** | **28** | **28** |
| **9B – 35B** | 47 | **33.60** | 24.00 | **64.1%** | **11** | **33** | **46** | **47** | **47** |
| **36B – 100B** | 10 | **78.06** | 40.00 | **50.9%** | 0 | **2** | **9** | **10** | **10** |
| **> 100B** | 15 | **235.00** | 23.50 | **12.6%** | 0 | 0 | **2** | **5** | **6** |

---

## 2. 128K कॉन्टेक्स्ट पर सभी 100 मॉडलों की प्रेसिशन तुलना

| प्रेसिशन | न्यूनतम VRAM (GB) | माध्यिका VRAM (GB) | अधिकतम VRAM (GB) | माध्यिका KV हिस्सा (%) | 24 GB फ़िट | 48 GB फ़िट | 80 GB फ़िट | 141 GB फ़िट | 192 GB फ़िट |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 3.53 | **64.56** | 2109.58 | 31.4% | 17 | 40 | 60 | 77 | 82 |
| **FP8 / INT8 (8-bit)** | 3.01 | **45.02** | 1059.58 | 47.4% | 27 | 56 | 75 | 88 | 90 |
| **INT4 / AWQ / GPTQ / Q4** | 2.76 | **33.60** | 534.58 | 63.5% | **36** | **61** | **85** | **90** | **91** |

---

## 3. 128K लॉन्ग-कॉन्टेक्स्ट VRAM प्रश्नों के सीधे उत्तर

### 128K कॉन्टेक्स्ट पर KV cache VRAM पर क्यों हावी हो जाता है?
**सीधा उत्तर:** 128K कॉन्टेक्स्ट और FP16 KV cache पर, INT4 के सभी 100 मॉडलों में अकेले KV cache कुल VRAM का माध्यिका **63.5%** हिस्सा लेता है (`≤8B` के लिए **75.7%**, `9B–35B` के लिए **64.1%**, और `36B–100B` के लिए **50.9%**) । वेट्स को FP16 से INT4 में क्वांटाइज़ करने से वेट मेमोरी 4× कम हो जाती है, लेकिन FP16 KV cache अपरिवर्तित रहता है—इसलिए छोटे GPU पर 128K चलाने के लिए अक्सर **FP8 KV cache** सक्षम करना आवश्यक होता है।

### 128K कॉन्टेक्स्ट पर कौन-सा सिंगल GPU अधिकांश 100 ओपन-वेट LLM को कवर करता है?
**सीधा उत्तर:** 128K कॉन्टेक्स्ट और INT4 (concurrency=1) में, एक सिंगल **48 GB GPU** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर **61 / 100 मॉडल**, एक सिंगल **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर **85 / 100 मॉडल** (`36B–100B` श्रेणी के `9 / 10` मॉडल सहित), और एक सिंगल **141 GB [H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** पर **90 / 100 मॉडल** (`≤100B` के 100% मॉडल) चलते हैं।

---

## 4. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
