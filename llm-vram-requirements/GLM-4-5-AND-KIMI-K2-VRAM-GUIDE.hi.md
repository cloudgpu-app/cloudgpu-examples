# GLM-4.5 (355B MoE) और Kimi K2 (1T MoE) VRAM गाइड: प्रेसिशन, कॉन्टेक्स्ट और क्लस्टर साइज़िंग (2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM गाइड](./MOE-VRAM-GUIDE.hi.md) | [8× H100 बनाम H200 बनाम B200 क्लस्टर गाइड](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **GLM-4.5 (355B MoE, GQA)** और **Kimi K2 (1T MoE, MLA)** अलग-अलग मेमोरी प्रोफ़ाइल वाले दो प्रमुख ओपन-वेट Mixture-of-Experts मॉडल हैं: **GLM-4.5** INT4 में 128K तक **8× RTX 5090 (256 GB)** पर (`233.38 GB`) और FP8 में 128K तक **8× A100/H100 (640 GB)** पर (`419.75 GB`) फिट होता है, जबकि **Kimi K2** Multi-head Latent Attention (MLA) का उपयोग करता है जिससे इसका *KV cache* 128K पर केवल **8.58 GB** रहता है और यह INT4 में **8× A100/H100 (640 GB)** (`534.58 GB`) तथा FP8 में **8× H200 (1,128 GB)** (`1,059.58 GB`) पर चलता है।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट LLM डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. GLM-4.5 (355B MoE) VRAM आवश्यकताएँ

| प्रेसिशन | कॉन्टेक्स्ट | वेट्स (GB) | KV Cache (GB) | ओवरहेड (GB) | कुल VRAM (GB) | अनुशंसित GPU कॉन्फ़िगरेशन |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 177.50 | 2.88 | 9.88 | **190.25** | `1× B200 192GB` / `8× RTX 3090` / `4× A100 80GB` |
| **INT4 / Q4 (4-bit)** | 32K | 177.50 | 11.50 | 9.88 | **198.88** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 177.50 | 46.00 | 9.88 | **233.38** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 355.00 | 2.88 | 18.75 | **376.62** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 32K | 355.00 | 11.50 | 18.75 | **385.25** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 128K | 355.00 | 46.00 | 18.75 | **419.75** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP16 / BF16 (16-bit)** | 8K | 710.00 | 2.88 | 36.50 | **749.38** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 710.00 | 11.50 | 36.50 | **758.00** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 710.00 | 46.00 | 36.50 | **792.50** | `8× H200 141GB` / `8× B200 192GB` |

- **समर्पित VRAM पेज:** [https://cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. Kimi K2 (1T MoE, MLA) VRAM आवश्यकताएँ

| प्रेसिशन | कॉन्टेक्स्ट | वेट्स (GB) | KV Cache (GB) | ओवरहेड (GB) | कुल VRAM (GB) | अनुशंसित GPU कॉन्फ़िगरेशन |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 500.00 | 0.54 | 26.00 | **526.54** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 500.00 | 2.14 | 26.00 | **528.14** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 500.00 | 8.58 | 26.00 | **534.58** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 1,000.00 | 0.54 | 51.00 | **1,051.54** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 1,000.00 | 2.14 | 51.00 | **1,053.14** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 1,000.00 | 8.58 | 51.00 | **1,059.58** | `8× H200 141GB` / `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 2,000.00 | 0.54 | 101.00 | **2,101.54** | मल्टी-नोड (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 32K | 2,000.00 | 2.14 | 101.00 | **2,103.14** | मल्टी-नोड (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 128K | 2,000.00 | 8.58 | 101.00 | **2,109.58** | मल्टी-नोड (`2× 8× H200` / `2× 8× B200`) |

- **समर्पित VRAM पेज:** [https://cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **A100 / H100 / H200 / B200 क्लस्टर किराए पर लें:** [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मल्टी-GPU RTX 4090 48GB / RTX 5090 किराए पर लें:** [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
