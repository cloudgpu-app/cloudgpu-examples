# Dense बनाम MoE और GQA बनाम MLA ओपन-वेट LLM VRAM सारांश गाइड (100 मॉडल, 2026)

[← हिन्दी डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM गाइड (हिन्दी)](./MOE-VRAM-GUIDE.hi.md) | [KV Cache स्केलिंग (GQA बनाम MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.hi.md)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। **8K, 32K, और 128K** कॉन्टेक्स्ट लंबाई पर **Dense मॉडल** (80 मॉडल, सभी GQA) और **Mixture-of-Experts (MoE) मॉडल** (20 मॉडल: 13 GQA + 7 MLA) के बीच GPU VRAM खपत में कितना अंतर होता है? अपने **100 ओपन-वेट LLM मॉडल डेटासेट** (`open_llm_vram_dataset.csv`) से हमने 45-पंक्ति की व्युत्पन्न सारांश तालिका ([`open_llm_vram_architecture_summary.csv`](./open_llm_vram_architecture_summary.csv) / [`.jsonl`](./open_llm_vram_architecture_summary.jsonl)) तैयार की है, जो **24GB, 48GB, 80GB, और 192GB** सिंगल GPU पर माध्यिका कुल VRAM, KV cache हिस्सा, और फिट होने वाले मॉडलों की संख्या की तुलना करती है (`कुल VRAM = वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`, सिंगल-यूज़र, FP16 KV cache)।

---

## 1. समग्र VRAM तुलना: Dense (80 मॉडल) बनाम MoE (20 मॉडल)

| आर्किटेक्चर | कॉन्टेक्स्ट | प्रेसिशन | माध्यिका कुल VRAM (GB) | माध्यिका KV Cache (GB) | औसत KV हिस्सा (%) | 24 GB फिट | 48 GB फिट | 80 GB फिट | 192 GB फिट |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (80)** | **8K** | FP16 / BF16 | 28.95 | 1.25 | 5.50% | 38 | 51 | 70 | 78 |
| **Dense (80)** | **8K** | FP8 / INT8 | 16.04 | 1.25 | 9.27% | 51 | 70 | 76 | 79 |
| **Dense (80)** | **8K** | INT4 / Q4 | 9.36 | 1.25 | 14.61% | **70** | **78** | **79** | **79** |
| **Dense (80)** | **32K** | FP16 / BF16 | 34.45 | 5.00 | 17.17% | 35 | 49 | 68 | 78 |
| **Dense (80)** | **32K** | FP8 / INT8 | 21.35 | 5.00 | 26.31% | 47 | 70 | 70 | 79 |
| **Dense (80)** | **32K** | INT4 / Q4 | 14.65 | 5.00 | 37.33% | **56** | **70** | **79** | **79** |
| **Dense (80)** | **128K** | FP16 / BF16 | 55.59 | 20.00 | 41.00% | 17 | 38 | 55 | 75 |
| **Dense (80)** | **128K** | FP8 / INT8 | 40.47 | 20.00 | 54.67% | 25 | 51 | 68 | 79 |
| **Dense (80)** | **128K** | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | **33** | **54** | **76** | **79** |
| **MoE (20)** | **8K** | FP16 / BF16 | 272.85 | 0.75 | 0.50% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **8K** | FP8 / INT8 | 137.50 | 0.75 | 0.98% | 3 | 6 | 7 | 11 |
| **MoE (20)** | **8K** | INT4 / Q4 | 69.83 | 0.75 | 1.88% | **6** | **7** | **11** | **13** |
| **MoE (20)** | **32K** | FP16 / BF16 | 276.31 | 3.00 | 1.94% | 0 | 3 | 5 | 7 |
| **MoE (20)** | **32K** | FP8 / INT8 | 140.97 | 3.00 | 3.72% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **32K** | INT4 / Q4 | 73.30 | 3.00 | 6.88% | **5** | **7** | **10** | **12** |
| **MoE (20)** | **128K** | FP16 / BF16 | 290.19 | 12.00 | 7.10% | 0 | 2 | 5 | 7 |
| **MoE (20)** | **128K** | FP8 / INT8 | 158.25 | 12.00 | 12.67% | 2 | 5 | 7 | 11 |
| **MoE (20)** | **128K** | INT4 / Q4 | 92.62 | 12.00 | **20.98%** | **3** | **7** | **9** | **12** |

---

## 2. 128K लॉन्ग-कॉन्टेक्स्ट विवरण: Dense (GQA) बनाम MoE (GQA) बनाम MoE (MLA)

| आर्किटेक्चर और KV प्रकार | मॉडल संख्या | प्रेसिशन | माध्यिका कुल VRAM (GB) | माध्यिका KV Cache (GB) | औसत KV हिस्सा (%) | 24 GB फिट | 48 GB फिट | 80 GB फिट | 192 GB फिट |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (GQA)** | 80 | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | 33 | 54 | 76 | 79 |
| **MoE (GQA)** | 13 | INT4 / Q4 | 79.65 | 23.00 | **26.94%** | 1 | 5 | 7 | 10 |
| **MoE (MLA)** | 7 | INT4 / Q4 | 361.85 | **8.58** | **9.91%** | 2 | 2 | 2 | 2 |

---

## 3. आर्किटेक्चर VRAM प्रश्नों के सीधे उत्तर

### 128K कॉन्टेक्स्ट पर Dense मॉडलों में KV cache हावी क्यों होता है, लेकिन MoE मॉडलों में नहीं?
**सीधा उत्तर:** क्योंकि **MoE मॉडल के सभी एक्सपर्ट्स को VRAM में लोड रहना पड़ता है** (जिससे वेट मेमोरी बहुत अधिक होती है: 8K INT4 में माध्यिका **69.83 GB** बनाम Dense के लिए **9.36 GB**), जबकि **MLA (Multi-head Latent Attention)** KV cache को भारी रूप से संपीड़ित करता है। 128K INT4 पर, Dense मॉडलों में KV cache कुल VRAM का औसतन **67.28%** लेता है, जबकि GQA MoE मॉडलों में **26.94%** और [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) व [DeepSeek-V3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) जैसे MLA MoE मॉडलों में केवल **9.91%** (माध्यिका **8.58 GB**)।

### एक सिंगल 24GB, 80GB, या 192GB GPU पर कितने MoE मॉडल फिट होते हैं?
**सीधा उत्तर:** हमारे डेटासेट के **20 ओपन-वेट MoE मॉडलों** में से (32K कॉन्टेक्स्ट, INT4): **5 मॉडल** एक **24 GB GPU** ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर, **7 मॉडल** **48 GB** ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर, **10 मॉडल** **80 GB** ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर, और **12 मॉडल** एक **192 GB** ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर फिट होते हैं। शेष 8 बड़े MoE मॉडलों के लिए मल्टी-GPU क्लस्टर (`4×` या `8×` H100/H200/B200) आवश्यक है।

---

## 4. संबंधित CloudGPU संसाधन

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य के लिए प्राइसिंग पेज देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता (डिप्लॉय पेज के अनुसार):** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*यह गाइड **CloudGPU टीम** (`https://cloudgpu.app`) द्वारा संचालित है।*
