# GPT-OSS-120B और GPT-OSS-20B VRAM गाइड: प्रेसिशन, कॉन्टेक्स्ट और GPU चयन (2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM गाइड](./MOE-VRAM-GUIDE.hi.md) | [सिंगल 80GB A100 बनाम H100 गाइड](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **GPT-OSS-120B (116.8B MoE)** और **GPT-OSS-20B (21.0B MoE)** दोनों कॉम्पैक्ट *KV cache* के साथ Grouped-Query Attention (GQA) का उपयोग करते हैं, जिससे **128K** तक के लंबे कॉन्टेक्स्ट पर भी KV मेमोरी की वृद्धि सीमित रहती है।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट LLM डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. GPT-OSS-120B (116.8B MoE) VRAM आवश्यकताएँ

| प्रेसिशन | कॉन्टेक्स्ट | वेट्स (GB) | KV Cache (GB) | ओवरहेड (GB) | कुल VRAM (GB) | अनुशंसित GPU कॉन्फ़िगरेशन |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 58.40 | 0.56 | 3.92 | **62.88** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4 (4-bit)** | 32K | 58.40 | 2.25 | 3.92 | **64.57** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4 (4-bit)** | 128K | 58.40 | 9.00 | 3.92 | **71.32** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **FP8 / INT8 (8-bit)** | 8K | 116.80 | 0.56 | 6.84 | **124.20** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8 (8-bit)** | 32K | 116.80 | 2.25 | 6.84 | **125.89** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8 (8-bit)** | 128K | 116.80 | 9.00 | 6.84 | **132.64** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP16 / BF16 (16-bit)** | 8K | 233.60 | 0.56 | 12.68 | **246.84** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16 (16-bit)** | 32K | 233.60 | 2.25 | 12.68 | **248.53** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16 (16-bit)** | 128K | 233.60 | 9.00 | 12.68 | **255.28** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |

- **समर्पित VRAM पेज:** [https://cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. GPT-OSS-20B (21.0B MoE) VRAM आवश्यकताएँ

| प्रेसिशन | कॉन्टेक्स्ट | वेट्स (GB) | KV Cache (GB) | ओवरहेड (GB) | कुल VRAM (GB) | अनुशंसित GPU कॉन्फ़िगरेशन |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 10.50 | 0.38 | 1.52 | **12.40** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4 (4-bit)** | 32K | 10.50 | 1.50 | 1.52 | **13.53** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4 (4-bit)** | 128K | 10.50 | 6.00 | 1.52 | **18.02** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 8K | 21.00 | 0.38 | 2.05 | **23.43** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 32K | 21.00 | 1.50 | 2.05 | **24.55** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP8 / INT8 (8-bit)** | 128K | 21.00 | 6.00 | 2.05 | **29.05** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP16 / BF16 (16-bit)** | 8K | 42.00 | 0.38 | 3.10 | **45.48** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16 (16-bit)** | 32K | 42.00 | 1.50 | 3.10 | **46.60** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16 (16-bit)** | 128K | 42.00 | 6.00 | 3.10 | **51.10** | `1× A100 80GB` / `4× RTX 3090` |

- **समर्पित VRAM पेज:** [https://cloudgpu.app/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **RTX 3090 / RTX 4090 / RTX 5090 किराए पर लें:** [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **L40S / A100 / H100 / H200 किराए पर लें:** [L40S 48GB](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
