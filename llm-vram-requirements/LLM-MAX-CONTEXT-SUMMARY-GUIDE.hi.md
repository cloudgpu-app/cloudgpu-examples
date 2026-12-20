# सिंगल-GPU अधिकतम कॉन्टेक्स्ट क्षमता सारांश गाइड (24GB से 192GB VRAM, FP16 बनाम FP8 KV Cache)

[← हिन्दी डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [क्वांटाइज़ेशन VRAM बचत सारांश (हिन्दी)](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.hi.md)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। यह सीधा-उत्तर संदर्भ सारांशित करता है कि हमारे पब्लिक डेटासेट के **100 ओपन-वेट LLM मॉडलों** में से कितने मॉडल 6 VRAM श्रेणियों (**24GB, 32GB, 48GB, 80GB, 141GB, 192GB**) में **सिंगल GPU** पर **8K, 32K, 128K, और 256K कॉन्टेक्स्ट** के साथ चल सकते हैं, जिसमें **FP16 KV cache** बनाम **FP8 KV cache** की तुलना की गई है (`open_llm_vram_max_context_by_gpu.csv` और `open_llm_vram_max_context_summary.csv`)।

- **संरचित डेटा:** [open_llm_vram_max_context_summary.csv](./open_llm_vram_max_context_summary.csv) | [open_llm_vram_max_context_summary.jsonl](./open_llm_vram_max_context_summary.jsonl)
- **इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य और रियल-टाइम उपलब्धता (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद — नवीनतम मूल्य व उपलब्धता के लिए वेबसाइट देखें):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## प्रमुख सीधे उत्तर (एक नज़र में)

1. **सिंगल 24GB GPU (RTX 3090 / RTX 4090), INT4/Q4 में:**
   - 8K कॉन्टेक्स्ट पर **76 / 100 मॉडल**, 32K (FP16 KV) पर **61 / 100**, और 128K (FP16 KV) पर **36 / 100 मॉडल** फिट होते हैं।
   - **FP8 KV cache** सक्षम करने से एक 24GB GPU पर 128K क्षमता **36 → 56 मॉडल (+20 मॉडल)** और 256K क्षमता **18 → 36 मॉडल (2×)** हो जाती है।
2. **सिंगल 32GB GPU (RTX 5090) बनाम 48GB GPU (RTX 4090 48GB / L40S), INT4/Q4 में:**
   - **32GB:** 8K पर **77**, 32K (FP16 KV) पर **76**, और 128K पर **45** (FP8 KV के साथ **62**) मॉडल फिट होते हैं।
   - **48GB:** 8K पर **85**, 32K (FP16 KV) पर **77** (FP8 KV के साथ **85**), और 128K पर **61** (FP8 KV के साथ **76**) मॉडल फिट होते हैं।
3. **सिंगल 80GB (A100/H100), 141GB (H200), और 192GB (B200) GPU:**
   - **80GB INT4/Q4:** 8K पर **90** और 128K पर **85** (FP8 KV के साथ **88**) मॉडल।
   - **141GB INT4/Q4:** 8K पर **91** और 128K पर **90** (FP8 KV के साथ **91**) मॉडल।
   - **192GB INT4/Q4:** 8K पर **92** और 128K पर **91** मॉडल; यहाँ तक कि **FP16/BF16** में भी सिंगल 192GB GPU 8K पर **85** और 128K पर **82** (FP8 KV के साथ **85**) मॉडल फिट करता है।

---

## INT4 / Q4 सिंगल-GPU अधिकतम कॉन्टेक्स्ट सारांश (100 ओपन-वेट LLM)

| GPU VRAM | उदाहरण GPU | KV Cache | 8K फिट | 32K फिट | 128K फिट | 256K फिट | माध्यिका अधिकतम टोकन (फिट मॉडल) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24 GB** | RTX 3090 / RTX 4090 | FP16 KV | 76 | 61 | 36 | 18 | 118,013 |
| **24 GB** | RTX 3090 / RTX 4090 | FP8 KV | 76 | 75 | 56 | 36 | 236,027 |
| **32 GB** | RTX 5090 | FP16 KV | 77 | 76 | 45 | 25 | 167,706 |
| **32 GB** | RTX 5090 | FP8 KV | 77 | 77 | 62 | 45 | 335,413 |
| **48 GB** | RTX 4090 48GB / L40S | FP16 KV | 85 | 77 | 61 | 43 | 265,355 |
| **48 GB** | RTX 4090 48GB / L40S | FP8 KV | 85 | 85 | 76 | 61 | 530,710 |
| **80 GB** | A100 80GB / H100 80GB | FP16 KV | 90 | 89 | 85 | 62 | 456,556 |
| **80 GB** | A100 80GB / H100 80GB | FP8 KV | 90 | 90 | 88 | 85 | 913,112 |
| **141 GB** | H200 141GB | FP16 KV | 91 | 91 | 90 | 88 | 874,840 |
| **141 GB** | H200 141GB | FP8 KV | 91 | 91 | 91 | 90 | 1,749,680 |
| **192 GB** | B200 192GB | FP16 KV | 92 | 91 | 91 | 90 | 1,204,944 |
| **192 GB** | B200 192GB | FP8 KV | 92 | 91 | 91 | 91 | 2,409,889 |

---

## FP8 / INT8 और FP16 / BF16 सिंगल-GPU 128K कॉन्टेक्स्ट क्षमता (FP16 KV → FP8 KV)

| GPU VRAM | FP8 वेट्स (8K फिट) | FP8 वेट्स (128K फिट: FP16→FP8 KV) | FP16 वेट्स (8K फिट) | FP16 वेट्स (128K फिट: FP16→FP8 KV) |
| :--- | ---: | ---: | ---: | ---: |
| **24 GB** | 54 | 27 → 39 | 38 | 17 → 25 |
| **32 GB** | 59 | 39 → 50 | 42 | 26 → 34 |
| **48 GB** | 76 | 56 → 61 | 54 | 40 → 49 |
| **80 GB** | 83 | 75 → 77 | 75 | 60 → 62 |
| **141 GB** | 89 | 88 → 88 | 77 | 77 → 77 |
| **192 GB** | 90 | 90 → 90 | 85 | 82 → 85 |

---

## सूत्र और संबंधित टूल

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

किसी भी मॉडल और GPU के लिए सटीक अधिकतम कॉन्टेक्स्ट लंबाई की गणना [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर करें, तथा नवीनतम GPU मूल्य और उपलब्धता [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें।

*यह गाइड **CloudGPU टीम** (`https://cloudgpu.app`) द्वारा संचालित है।*
