# 2× और 4× डेटासेंटर GPU LLM गाइड: A100 / H100 / H200 / B200 (160GB–768GB) साइज़िंग (2026)

[← डेटासेट README पर वापस जाएं](./README.hi.md) | [इंटरएक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [8× H100 बनाम H200 बनाम B200 क्लस्टर गाइड](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md) | [मल्टी-GPU फिट मैट्रिक्स CSV](./open_llm_vram_multi_gpu_fit_matrix.csv)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। कई प्रोडक्शन LLM डिप्लॉयमेंट के लिए पूर्ण 8-GPU नोड की आवश्यकता नहीं होती: **2× और 4× डेटासेंटर GPU कॉन्फ़िगरेशन** (**160 GB से 768 GB कुल VRAM**) INT4/FP8 में **91% से 100%** ओपन-वेट LLMs को कवर करते हैं—जिसमें केवल **4× B200 (768 GB)** पर **DeepSeek-R1/V3 671B (FP8, 128K कॉन्टेक्स्ट, 714.13 GB)** चलाना भी शामिल है।

नीचे दिए गए सभी आंकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv` और `open_llm_vram_multi_gpu_fit_matrix.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV कैश + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. 100 ओपन-वेट LLMs में से कितने 2× और 4× डेटासेंटर GPU टियर पर फिट होते हैं?

| कॉन्फ़िगरेशन (कुल VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | मुख्य क्षमता माइलस्टोन |
|---|---|---|---|---|
| **2× A100 / 2× H100 80GB (160 GB)** | **91 / 91 / 91** | **90 / 90 / 88** | **84 / 82 / 77** | **70B FP16 32K** (`159.26 GB`) और **123B–141B FP8 32K** फिट |
| **2× H200 141GB (282 GB)** | **95 / 95 / 94** | **91 / 91 / 91** | **89 / 89 / 88** | **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) और **405B INT4 128K** फिट |
| **4× A100 / 4× H100 80GB (320 GB)** | **95 / 95 / 95** | **91 / 91 / 91** | **90 / 90 / 89** | **480B INT4 128K** (`284.00 GB`) और **141B FP16 32K** (`304.10 GB`) फिट |
| **2× B200 192GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | केवल 2 GPU पर **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) अनलॉक |
| **4× H200 141GB (564 GB)** | **100 / 100 / 100** | **95 / 95 / 95** | **91 / 91 / 91** | **100/100 INT4 128K** (1T Kimi K2 सहित) और **480B FP8 128K** फिट |
| **4× B200 192GB (768 GB)** | **100 / 100 / 100** | **99 / 99 / 99** | **92 / 92 / 91** | केवल 4 GPU पर **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) अनलॉक |

---

## 2. त्वरित चयन नियम (TP=2 / TP=4 डेटासेंटर नोड्स)

- **2× A100 / 2× H100 (160 GB):** **70B FP16** (32K तक) और **123B–141B FP8** (32K तक) के लिए उपयुक्त।
- **2× H200 (282 GB) या 4× A100 / 4× H100 (320 GB):** **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) और **Llama 3.1 405B / Qwen3-Coder-480B INT4 128K** अनलॉक करता है।
- **2× B200 (384 GB):** केवल **2 GPUs** पर **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`, INT4 में **99/100** मॉडल) चलाता है।
- **4× H200 (564 GB):** **INT4 128K में 100/100 मॉडल** (**Kimi K2 1T MoE** `534.58 GB` सहित) और **FP8 128K में 95/100** (480B तक) प्राप्त करता है।
- **4× B200 (768 GB):** **FP8 128K में 99/100 मॉडल** प्राप्त करता है और आधे 8-GPU नोड पर **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) चलाता है।

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **A100 80GB किराए पर लें:** [https://cloudgpu.app/hi/rent-a100-80gb](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H100 80GB किराए पर लें:** [https://cloudgpu.app/hi/rent-h100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H200 141GB किराए पर लें:** [https://cloudgpu.app/hi/rent-h200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **B200 192GB किराए पर लें:** [https://cloudgpu.app/hi/rent-b200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरएक्टिव GPU VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, नष्ट करने पर बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
