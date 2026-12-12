# دليل اختيار فئة ذاكرة GPU الفردية: 24 GB / 32 GB / 48 GB / 80 GB / 141 GB / 192 GB (2026)

[← العودة إلى بطاقة البيانات بالعربية](./README.ar.md) | [English Version](./GPU-TIER-SELECTION-GUIDE.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). يحدد اختيار سعة ذاكرة GPU الفردية (VRAM) نماذج LLM مفتوحة الأوزان التي يمكن تشغيلها مباشرةً دون الحاجة إلى توازي الموترات عبر عدة بطاقات، كما يحدد مساحة ذاكرة KV Cache المتاحة للسياق الطويل.

جميع أعداد النماذج وأرقام الذاكرة أدناه مأخوذة مباشرةً من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، وبنفس معادلة [حاسبة VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`إجمالي VRAM = الأوزان + KV Cache + 1 GB + 5% من الأوزان`).

---

## 1. كم نموذجاً من أصل 100 نموذج يعمل على كل فئة GPU فردية؟ (Concurrency = 1، FP16 KV)

| فئة VRAM | أمثلة البطاقات | 8K INT4 | 8K INT8/FP8 | 8K FP16 | 32K INT4 | 32K INT8/FP8 | 32K FP16 | صفحة CloudGPU |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 54 / 100 | 38 / 100 | **61 / 100** | 49 / 100 | 35 / 100 | [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 59 / 100 | 42 / 100 | **76 / 100** | 58 / 100 | 38 / 100 | [استئجار GPU](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 76 / 100 | 54 / 100 | **77 / 100** | 75 / 100 | 52 / 100 | [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 83 / 100 | 75 / 100 | **89 / 100** | 77 / 100 | 73 / 100 | [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 89 / 100 | 77 / 100 | **91 / 100** | 88 / 100 | 77 / 100 | [استئجار GPU](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 90 / 100 | 85 / 100 | **91 / 100** | 90 / 100 | 85 / 100 | [استئجار GPU](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. اختيار GPU فردي لـ 9 نماذج شائعة عند سياق 32K (Concurrency = 1)

| النموذج | إجمالي INT4 | أقل GPU لـ INT4 | إجمالي INT8/FP8 | أقل GPU لـ INT8/FP8 | إجمالي FP16/BF16 | أقل GPU لـ FP16 | صفحة تفاصيل VRAM |
|---|---:|---|---:|---|---:|---|---|
| **Llama 3.1 8B Instruct** | 9.22 GB | 24 GB (RTX 4090) | 13.43 GB | 24 GB (RTX 4090) | 21.86 GB | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Mistral Small 3.1 24B** | 18.60 GB | 24 GB (RTX 4090) | 31.20 GB | 32 GB (RTX 5090) | 56.40 GB | 80 GB (A100 / H100) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-30B-A3B (MoE)** | 20.01 GB | 24 GB (RTX 4090) | 36.02 GB | 48 GB (L40S) | 68.05 GB | 80 GB (A100 / H100) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-32B** | 26.22 GB | 32 GB (RTX 5090) | 43.44 GB | 48 GB (L40S) | 77.88 GB | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 30.88 GB | 32 GB (RTX 5090) | 45.27 GB | 48 GB (L40S) | 74.04 GB | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 48.06 GB | 80 GB (A100 / H100)* | 85.13 GB | 141 GB (H200) | 159.26 GB | 192 GB (B200) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B-Instruct** | 49.17 GB | 80 GB (A100 / H100)* | 87.34 GB | 141 GB (H200) | 163.67 GB | 192 GB (B200) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |
| **GPT-OSS-120B (MoE)** | 64.57 GB | 80 GB (A100 / H100) | 125.89 GB | 141 GB (H200) | 248.53 GB | Multi-GPU | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Qwen3-235B-A22B (MoE)** | 130.25 GB | 141 GB (H200) | 253.62 GB | Multi-GPU | 500.38 GB | Multi-GPU | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |

*\*عند سياق 8K (دقة INT4، concurrency = 1)، يعمل كل من Llama 3.3 70B (40.56 GB) وQwen2.5-72B (41.67 GB) على بطاقة واحدة بسعة 48 GB (مثل L40S).*

---

## 3. إجابات مباشرة لأسئلة اختيار GPU الشائعة

### ما الفرق العملي عند الترقية من 24 GB (RTX 4090) إلى 32 GB (RTX 5090)؟
عند **8K INT4** يتقارب العددان (76 مقابل 77 من أصل 100)، لكن عند **32K INT4** تفتح **بطاقة 32 GB عدد 15 نموذجاً إضافياً** (**76 / 100** مقابل **61 / 100**)، منها تشغيل **Qwen3-32B** (26.22 GB) و**Gemma 3 27B IT** (30.88 GB) بسياق 32K كامل، إضافة إلى **Mistral Small 3.1 24B بدقة FP8/INT8 (31.20 GB)**.

### متى تختار 48 GB (L40S) مقابل 80 GB (A100 / H100)؟
- **اختر 48 GB:** لتشغيل نماذج **24B–32B عند 32K بدقة INT8/FP8** (75 / 100 نموذج)، أو نماذج **70B–72B عند 8K بدقة INT4** (يحتاج Llama 3.3 70B إلى 40.56 GB).
- **اختر 80 GB:** لتشغيل **70B–72B عند 32K–128K بدقة INT4** (يحتاج Llama 3.3 70B عند 32K إلى 48.06 GB مع هامش مريح للتوازي)، أو **120B MoE بدقة INT4** (يحتاج GPT-OSS-120B إلى 64.57 GB)، أو **24B–32B بدقة FP16/BF16 الكاملة** (73 / 100 نموذج).

### أي بطاقة فردية تشغّل 70B بدقة FP8/FP16 أو 235B MoE دون تعدد بطاقات؟
- **141 GB (H200):** تشغّل **Llama 3.3 70B** (85.13 GB) و**Qwen2.5-72B** (87.34 GB) و**GPT-OSS-120B** (125.89 GB) عند **32K FP8/INT8**، إضافة إلى **Qwen3-235B-A22B عند 32K INT4 (130.25 GB)**.
- **192 GB (B200):** تشغّل **Llama 3.3 70B (159.26 GB)** و**Qwen2.5-72B (163.67 GB)** بدقة **32K FP16/BF16 الكاملة**، إضافة إلى **GLM-4.5 355B MoE عند 8K INT4 (190.25 GB)**.

---

## 4. الأسعار والتوفّر على CloudGPU

تعتمد CloudGPU **الفوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع الأسعار الحالية في [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) والتوفّر الفعلي في [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*بصيانة **فريق CloudGPU** (`https://cloudgpu.app`).*
