# ओपन-वेट LLM क्वांटाइज़ेशन VRAM बचत सारांश गाइड (FP16 → FP8 और INT4, 100 मॉडल, 2026)

[← हिन्दी डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [क्वांटाइज़ेशन VRAM गाइड (हिन्दी)](./QUANTIZATION-VRAM-GUIDE.hi.md) | [अधिकतम कॉन्टेक्स्ट / GPU (हिन्दी)](./MAX-CONTEXT-BY-GPU.hi.md)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। जब **KV cache** और **रनटाइम ओवरहेड** को भी शामिल किया जाए, तो वेट क्वांटाइज़ेशन वास्तव में कितना कुल GPU VRAM बचाता है? अपने **100 ओपन-वेट LLM मॉडल डेटासेट** (`open_llm_vram_dataset.csv`) से हमने 30-पंक्ति की व्युत्पन्न सारांश तालिका ([`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_savings_summary.jsonl)) तैयार की है, जो **8K, 32K, और 128K** कॉन्टेक्स्ट लंबाई पर **FP16 → FP8 (8-bit)** और **FP16 → INT4 (4-bit)** से कुल VRAM में सटीक कमी और सिंगल-GPU फिट में वृद्धि को मापती है (`कुल VRAM = मॉडल वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`, सिंगल-यूज़र, FP16 KV cache)।

---

## 1. सभी 100 मॉडलों में क्वांटाइज़ेशन VRAM बचत (8K / 32K / 128K कॉन्टेक्स्ट)

| कॉन्टेक्स्ट | क्वांटाइज़ेशन परिवर्तन | FP16 माध्यिका VRAM (GB) | लक्ष्य माध्यिका VRAM (GB) | माध्यिका बचत (GB) | औसत VRAM बचत (%) | 24 GB पर फिट (FP16 → लक्ष्य) | 48 GB पर फिट (FP16 → लक्ष्य) | 80 GB पर फिट (FP16 → लक्ष्य) |
|---|---|---:|---:|---:|---:|---|---|---|
| **8K** | **FP16 → FP8** | 34.66 | 18.20 | 16.49 | **45.16%** | 38 → **54** | 54 → **76** | 75 → **83** |
| **8K** | **FP16 → INT4** | 34.66 | 10.34 | 24.73 | **67.73%** | 38 → **76** | 54 → **85** | 75 → **90** |
| **32K** | **FP16 → FP8** | 38.37 | 24.61 | 16.49 | **40.81%** | 35 → **49** | 52 → **75** | 73 → **77** |
| **32K** | **FP16 → INT4** | 38.37 | 16.89 | 24.73 | **61.22%** | 35 → **61** | 52 → **77** | 73 → **89** |
| **128K** | **FP16 → FP8** | 64.56 | 45.02 | 16.49 | **31.53%** | 17 → **27** | 40 → **56** | 60 → **75** |
| **128K** | **FP16 → INT4** | 64.56 | 33.60 | 24.73 | **47.29%** | 17 → **36** | 40 → **61** | 60 → **85** |

---

## 2. पैरामीटर श्रेणी के अनुसार क्वांटाइज़ेशन बचत (32K कॉन्टेक्स्ट)

| पैरामीटर श्रेणी | मॉडल संख्या | परिवर्तन | FP16 माध्यिका (GB) | लक्ष्य माध्यिका (GB) | माध्यिका बचत (GB) | औसत बचत (%) | 24 GB फिट | 48 GB फिट | 80 GB फिट |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **छोटे (1B–10B)** | 37 | FP16 → FP8 | 18.71 | 10.73 | 7.67 | 33.71% | 35 → 36 | 37 → 37 | 37 → 37 |
| **छोटे (1B–10B)** | 37 | FP16 → INT4 | 18.71 | 7.02 | 11.50 | 50.57% | 35 → **37** | 37 → 37 | 37 → 37 |
| **मध्यम (11B–35B)** | 38 | FP16 → FP8 | 56.40 | 31.20 | 25.20 | 42.81% | 0 → 13 | 15 → **38** | 36 → 38 |
| **मध्यम (11B–35B)** | 38 | FP16 → INT4 | 56.40 | 19.01 | 37.80 | 64.22% | 0 → **24** | 15 → **38** | 36 → 38 |
| **बड़े (36B–80B)** | 10 | FP16 → FP8 | 159.26 | 85.13 | 74.13 | 46.78% | 0 → 0 | 0 → 0 | 0 → 2 |
| **बड़े (36B–80B)** | 10 | FP16 → INT4 | 159.26 | 48.06 | 111.20 | 70.17% | 0 → 0 | 0 → 2 | 0 → **10** |
| **फ्रंटियर (81B+)** | 15 | FP16 → FP8 | 847.00 | 427.00 | 420.00 | 49.27% | 0 → 0 | 0 → 0 | 0 → 0 |
| **फ्रंटियर (81B+)** | 15 | FP16 → INT4 | 847.00 | 217.00 | 630.00 | 73.90% | 0 → 0 | 0 → 0 | 0 → 4 |

---

## 3. सामान्य क्वांटाइज़ेशन प्रश्नों के सीधे उत्तर

### क्या INT4 क्वांटाइज़ेशन वास्तव में कुल LLM VRAM को 75% कम कर देता है?
**सीधा उत्तर:** यह केवल मॉडल वेट्स (*weights*) के लिए सही है, कुल VRAM के लिए नहीं। हमारे 100-मॉडल डेटासेट में **FP16 → INT4** कुल VRAM को 8K कॉन्टेक्स्ट पर औसतन **67.73%**, 32K पर **61.22%**, और 128K पर **47.29%** कम करता है—क्योंकि केवल वेट्स को क्वांटाइज़ करने पर FP16 KV cache और स्थिर 1 GB रनटाइम ओवरहेड कम नहीं होते।

### सिंगल GPU पर FP8 या INT4 क्वांटाइज़ेशन से किस मॉडल आकार को सबसे अधिक लाभ होता है?
**सीधा उत्तर:** **11B–35B मध्यम मॉडल** (38 मॉडल)। 32K कॉन्टेक्स्ट पर FP16 में **38 में से 0 मॉडल** 24 GB GPU पर फिट होते हैं, जबकि FP8 में **13** और INT4 में **24 मॉडल** फिट हो जाते हैं; 48 GB GPU ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर FP8 या INT4 में **सभी 38 मॉडल** सिंगल GPU पर चल जाते हैं। इसी तरह **36B–80B श्रेणी के सभी 10 मॉडल** 32K कॉन्टेक्स्ट पर INT4 में एक **80 GB GPU** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर फिट हो जाते हैं (FP16 में 0 की तुलना में)।

---

## 4. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU रेंटल पेज:** [RTX 4090 (24 GB)](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*यह गाइड **CloudGPU टीम** (`https://cloudgpu.app`) द्वारा संचालित है।*
