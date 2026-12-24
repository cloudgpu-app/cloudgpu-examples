# ओपन-वेट LLM VRAM घटक विभाजन सारांश: वेट्स बनाम KV Cache बनाम ओवरहेड (100 मॉडल, 2026)

[← डेटासेट हिन्दी README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [कॉन्टेक्स्ट VRAM वृद्धि (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.hi.md) | [English Version](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। ओपन-वेट LLM चलाते समय GPU VRAM वास्तव में कहाँ खर्च होता है—**मॉडल वेट्स, KV cache, या रनटाइम ओवरहेड** में? हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) का उपयोग करते हुए, हमने **8K, 32K, और 128K** कॉन्टेक्स्ट लंबाई × **FP16, FP8, और INT4** वेट्स (`concurrency=1`, FP16 KV cache, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) के लिए 9 पंक्तियों की व्युत्पन्न घटक विभाजन तालिका ([`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) / [`.jsonl`](./open_llm_vram_component_breakdown_summary.jsonl)) तैयार की है।

---

## 1. 100 ओपन-वेट LLM में माध्यिका VRAM घटक विभाजन (कॉन्करेंसी = 1)

| कॉन्टेक्स्ट | प्रेसिशन | माध्यिका कुल VRAM (GB) | माध्यिका वेट्स (GB) | वेट्स हिस्सा (%) | माध्यिका KV Cache (GB) | KV हिस्सा (%) | माध्यिका ओवरहेड (GB) | ओवरहेड हिस्सा (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 34.66 | 31.40 | **89.3%** | 1.25 | 2.8% | 2.57 | 7.4% |
| **8K** | **FP8** | 18.20 | 15.70 | **84.0%** | 1.25 | 5.3% | 1.79 | 9.6% |
| **8K** | **INT4** | 10.34 | 7.85 | **75.0%** | 1.25 | 9.8% | 1.39 | 12.9% |
| **32K** | **FP16** | 38.37 | 31.40 | **82.6%** | 5.00 | 10.3% | 2.57 | 6.2% |
| **32K** | **FP8** | 24.61 | 15.70 | **72.9%** | 5.00 | 18.4% | 1.79 | 7.1% |
| **32K** | **INT4** | 16.89 | 7.85 | **59.0%** | 5.00 | **30.3%** | 1.39 | 8.8% |
| **128K** | **FP16** | 64.56 | 31.40 | **64.2%** | 20.00 | **31.4%** | 2.57 | 4.8% |
| **128K** | **FP8** | 45.02 | 15.70 | **48.4%** | 20.00 | **47.4%** | 1.79 | 4.8% |
| **128K** | **INT4** | 33.60 | 7.85 | **32.5%** | 20.00 | **63.5%** | 1.39 | 4.8% |

---

## 2. LLM मेमोरी संरचना प्रश्नों के सीधे उत्तर

### LLM VRAM का कितना प्रतिशत मॉडल वेट्स बनाम KV cache लेता है?
**सीधा उत्तर:** **8K कॉन्टेक्स्ट** (`concurrency=1`) पर सभी प्रेसिशन में **मॉडल वेट्स** VRAM पर हावी रहते हैं (FP16 में माध्यिका **89.3%**, FP8 में **84.0%**, INT4 में **75.0%**), जबकि FP16 KV cache **10%** से कम (`2.8%–9.8%`) रहता है। **128K कॉन्टेक्स्ट** पर क्वांटाइज़्ड मॉडलों में संतुलन पलट जाता है: **FP8** में वेट्स (**48.4%**) और KV cache (**47.4%**) लगभग बराबर होते हैं; **INT4** में **KV cache (63.5%)**, **मॉडल वेट्स (32.5%)** का लगभग दोगुना हो जाता है।

### वेट्स और KV cache के अलावा कितना रनटाइम ओवरहेड जोड़ना चाहिए?
**सीधा उत्तर:** CloudGPU कैलकुलेटर सूत्र (`Overhead = 1.0 GB + 5% × Weights`) के अनुसार, माध्यिका रनटाइम ओवरहेड INT4 में **1.39 GB**, FP8 में **1.79 GB**, और FP16 में **2.57 GB** है—जो 8K शॉर्ट-कॉन्टेक्स्ट INT4 मॉडलों में कुल VRAM का **12.9%** है, और 128K कॉन्टेक्स्ट पर KV cache बढ़ने के साथ **4.8%** रह जाता है।

---

## 3. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM इन्फ़रेंस और vLLM के लिए GPU रेंटल:** [LLM इन्फ़रेंस](https://cloudgpu.app/hi/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM होस्टिंग](https://cloudgpu.app/hi/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
