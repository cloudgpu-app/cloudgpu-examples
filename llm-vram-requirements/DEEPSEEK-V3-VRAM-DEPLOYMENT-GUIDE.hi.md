# DeepSeek-V3 और DeepSeek-V3.1 (671B MoE) + V2-Lite VRAM गाइड: MLA और क्लस्टर साइज़िंग (2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [DeepSeek-R1 परिवार गाइड](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.hi.md) | [8× H100 बनाम H200 बनाम B200 क्लस्टर गाइड](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। **DeepSeek-V3** और **DeepSeek-V3.1** (`671B` कुल पैरामीटर MoE) दोनों एक ही Multi-head Latent Attention (MLA) आर्किटेक्चर साझा करते हैं, जिससे सिंगल-यूज़र *KV cache* 8K पर केवल **0.54 GB** और 128K पर केवल **8.58 GB** रहता है। परिणामस्वरूप, दोनों मॉडल INT4 में **8× RTX 4090 48GB (384 GB)** (`353.81–361.85 GB`), नेटिव FP8 में **8× H200 (1,128 GB)** (`706.09–714.13 GB`), और FP16/BF16 में **8× B200 (1,536 GB)** (`1,410.64–1,418.68 GB`) पर फिट होते हैं।

नीचे दिए गए सभी आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट LLM डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV Cache + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. DeepSeek-V3 और DeepSeek-V3.1 (671B MoE, MLA) VRAM आवश्यकताएँ

| प्रेसिशन | कॉन्टेक्स्ट | वेट्स (GB) | KV Cache (GB) | ओवरहेड (GB) | कुल VRAM (GB) | अनुशंसित GPU कॉन्फ़िगरेशन |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 335.50 | 0.54 | 17.78 | **353.81** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 335.50 | 2.14 | 17.78 | **355.42** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 335.50 | 8.58 | 17.78 | **361.85** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 671.00 | 0.54 | 34.55 | **706.09** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 671.00 | 2.14 | 34.55 | **707.69** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 671.00 | 8.58 | 34.55 | **714.13** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 1,342.00 | 0.54 | 68.10 | **1,410.64** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 1,342.00 | 2.14 | 68.10 | **1,412.24** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 1,342.00 | 8.58 | 68.10 | **1,418.68** | `8× B200 192GB` |

- **समर्पित VRAM पेज:** [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [deepseek-v3-1](https://cloudgpu.app/vram/deepseek-v3-1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. DeepSeek-V2-Lite (15.7B MoE, MLA) सिंगल-GPU VRAM आवश्यकताएँ

| प्रेसिशन | कॉन्टेक्स्ट | वेट्स (GB) | KV Cache (GB) | ओवरहेड (GB) | कुल VRAM (GB) | अनुशंसित GPU कॉन्फ़िगरेशन |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K / 32K / 128K | 7.85 | 0.24 / 0.95 / 3.80 | 1.39 | **9.48 / 10.19 / 13.04** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 8K / 32K / 128K | 15.70 | 0.24 / 0.95 / 3.80 | 1.79 | **17.72 / 18.43 / 21.28** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP16 / BF16 (16-bit)** | 8K / 32K / 128K | 31.40 | 0.24 / 0.95 / 3.80 | 2.57 | **34.21 / 34.92 / 37.77** | `1× L40S 48GB` / `1× RTX 4090 48GB` |

- **समर्पित VRAM पेज:** [deepseek-v2-lite](https://cloudgpu.app/vram/deepseek-v2-lite?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **H200 / B200 / A100 क्लस्टर किराए पर लें:** [H200 141GB](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **RTX 4090 48GB / L40S / RTX 3090 किराए पर लें:** [RTX 4090 48GB](https://cloudgpu.app/hi/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
