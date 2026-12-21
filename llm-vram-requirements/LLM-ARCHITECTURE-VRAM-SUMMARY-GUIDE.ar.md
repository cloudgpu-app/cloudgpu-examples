# دليل ملخص VRAM لمعماريات Dense مقابل MoE وGQA مقابل MLA (100 نموذج LLM مفتوح الأوزان، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل MoE (العربية)](./MOE-VRAM-GUIDE.ar.md) | [توسّع KV Cache (GQA مقابل MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ar.md)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). ما مدى اختلاف استهلاك ذاكرة GPU (VRAM) بين نماذج **Dense** (80 نموذجًا، جميعها GQA) ونماذج **Mixture-of-Experts (MoE)** (20 نموذجًا: 13 GQA + 7 MLA) عبر أطوال السياق **8K و32K و128K**؟ انطلاقًا من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدولًا مشتقًا من 45 صفًا ([`open_llm_vram_architecture_summary.csv`](./open_llm_vram_architecture_summary.csv) / [`.jsonl`](./open_llm_vram_architecture_summary.jsonl)) يقارن وسيط إجمالي VRAM، ونسبة KV cache، وعدد النماذج الملائمة لبطاقة واحدة بسعة **24GB و48GB و80GB و192GB** (`إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`، مستخدم واحد، FP16 KV cache).

---

## 1. مقارنة VRAM الإجمالية: Dense (80 نموذجًا) مقابل MoE (20 نموذجًا)

| المعمارية | السياق | الدقة | وسيط إجمالي VRAM (GB) | وسيط KV Cache (GB) | متوسط نسبة KV (%) | يلائم 24 GB | يلائم 48 GB | يلائم 80 GB | يلائم 192 GB |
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

## 2. تفصيل السياق الطويل 128K: Dense (GQA) مقابل MoE (GQA) مقابل MoE (MLA)

| المعمارية ونوع KV | عدد النماذج | الدقة | وسيط إجمالي VRAM (GB) | وسيط KV Cache (GB) | متوسط نسبة KV (%) | يلائم 24 GB | يلائم 48 GB | يلائم 80 GB | يلائم 192 GB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense (GQA)** | 80 | INT4 / Q4 | 30.74 | 20.00 | **67.28%** | 33 | 54 | 76 | 79 |
| **MoE (GQA)** | 13 | INT4 / Q4 | 79.65 | 23.00 | **26.94%** | 1 | 5 | 7 | 10 |
| **MoE (MLA)** | 7 | INT4 / Q4 | 361.85 | **8.58** | **9.91%** | 2 | 2 | 2 | 2 |

---

## 3. إجابات مباشرة لأسئلة VRAM حسب المعمارية

### لماذا يهيمن KV cache على نماذج Dense عند سياق 128K وليس على نماذج MoE؟
**الإجابة المباشرة:** لأن **جميع خبراء نموذج MoE يجب أن يظلوا محمّلين في ذاكرة VRAM** (مما يرفع ذاكرة الأوزان إلى وسيط **69.83 GB** في INT4 عند 8K مقابل **9.36 GB** لنماذج Dense)، بينما تضغط تقنية **MLA (Multi-head Latent Attention)** ذاكرة KV cache بشكل كبير. عند سياق 128K بدقة INT4، يشكّل KV cache في المتوسط **67.28%** من إجمالي VRAM لنماذج Dense، مقابل **26.94%** لنماذج MoE ذات GQA، و**9.91%** فقط (بوسيط **8.58 GB**) لنماذج MoE ذات MLA مثل [DeepSeek-R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) و[DeepSeek-V3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### كم عدد نماذج MoE التي تلائم بطاقة GPU واحدة بسعة 24GB أو 80GB أو 192GB؟
**الإجابة المباشرة:** من بين **20 نموذج MoE مفتوح الأوزان** في مجموعة بياناتنا (عند سياق 32K بدقة INT4): يلائم **5 نماذج** بطاقة **24 GB** واحدة ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))، و**7 نماذج** بطاقة **48 GB** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4))، و**10 نماذج** بطاقة **80 GB** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4))، و**12 نموذجًا** بطاقة **192 GB** واحدة ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)). أما النماذج الـ 8 المتبقية فتتطلب عناقيد متعددة البطاقات (`4×` أو `8×` H100/H200/B200).

---

## 4. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
