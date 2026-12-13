# دليل VRAM للسياق الطويل 128K: قفزة الذاكرة من 8K إلى 128K وملاءمة GPU الفردي (2026)

[← العودة إلى README (العربية)](./README.ar.md) | [English](./LONG-CONTEXT-128K-VRAM-GUIDE.md) | [简体中文](./LONG-CONTEXT-128K-VRAM-GUIDE.zh.md) | [日本語](./LONG-CONTEXT-128K-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./LONG-CONTEXT-128K-VRAM-GUIDE.id.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md) | [السياق الأقصى / GPU (العربية)](./MAX-CONTEXT-BY-GPU.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يغيّر الانتقال من **سياق 8K** إلى **سياق 128K** (رموز أكثر بـ 16×) متطلبات حجم بطاقة GPU بشكل كبير. على بطاقة 24 GB، يتسع **76 / 100** نموذج مفتوح الأوزان عند 8K INT4 — ولكن **36 / 100** فقط تتسع عند 128K INT4 مع ذاكرة FP16 KV cache.

جميع الأعداد وأرقام VRAM أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، ومحسوبة بنفس المعادلات الدقيقة المستخدمة في [حاسبة VRAM لبطاقات GPU من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. كم نموذجاً من أصل 100 نموذج يتسع عند سياق 128K؟ (Concurrency = 1، FP16 KV)

| فئة GPU الفردي | بطاقات GPU النموذجية | 128K INT4 | 128K INT8 / FP8 | 128K FP16 / BF16 | صفحات التأجير على CloudGPU |
|---|---|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **36 / 100** | 27 / 100 | 17 / 100 | [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **45 / 100** | 39 / 100 | 26 / 100 | [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **61 / 100** | 56 / 100 | 40 / 100 | [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **85 / 100** | 75 / 100 | 60 / 100 | [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **90 / 100** | 88 / 100 | 77 / 100 | [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **91 / 100** | 90 / 100 | 82 / 100 | [B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. قفزة VRAM من 8K إلى 128K لـ 11 نموذجاً رئيسياً (أوزان INT4، Concurrency = 1، FP16 KV)

| النموذج | إجمالي VRAM عند 8K | إجمالي VRAM عند 128K | قفزة 8K → 128K | أقل GPU فردي عند 128K (INT4) | صفحة VRAM المخصصة |
|---|---:|---:|---:|---|---|
| **Gemma 3 27B IT** | 19.26 GB | **77.39 GB** | **+58.13 GB** | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 40.56 GB | **78.06 GB** | **+37.50 GB** | 80 GB (A100 / H100) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 20.22 GB | **50.22 GB** | **+30.00 GB** | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | 125.84 GB | **147.88 GB** | **+22.04 GB** | 192 GB (B200) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | 14.85 GB | **33.60 GB** | **+18.75 GB** | 48 GB (L40S) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 10.02 GB | **28.77 GB** | **+18.75 GB** | 32 GB (RTX 5090) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 6.22 GB | **21.22 GB** | **+15.00 GB** | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | 17.76 GB | **29.01 GB** | **+11.25 GB** | 32 GB (RTX 5090) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | 62.88 GB | **71.32 GB** | **+8.44 GB** | 80 GB (A100 / H100) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | 353.81 GB | **361.85 GB** | **+8.04 GB** | Multi-GPU (8× 48GB / 8× 80GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen 2.5 7B Instruct** | 5.43 GB | **11.99 GB** | **+6.56 GB** | 24 GB (RTX 4090) | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |

---

## 3. إجابات مباشرة على الأسئلة الشائعة حول السياق الطويل 128K

### هل تستطيع بطاقة 80 GB واحدة (A100 80GB أو H100) تشغيل Llama 3.3 70B بسياق 128K كامل؟
**إجابة مباشرة:** نعم، بدقة **INT4** وعند **concurrency = 1**. يتطلب **Llama 3.3 70B** ذاكرة قدرها **78.06 GB** عند 128K INT4 مع FP16 KV cache (35.30 GB أوزان + 40.00 GB KV cache + 2.76 GB هامش)، وهو ما يتسع بإحكام على **بطاقة 80 GB** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). ويؤدي تفعيل **FP8 KV cache** إلى تقليص ذاكرة KV لسياق 128K إلى النصف (من 40.00 GB إلى **20.00 GB**)، مما يخفض الإجمالي إلى **58.06 GB** ويترك هامشاً بنحو ~22 GB.

### لماذا يحتاج Gemma 3 27B إلى 77.39 GB عند سياق 128K — قريباً من Llama 3.3 70B؟
**إجابة مباشرة:** يحتوي **Gemma 3 27B IT** على `62 layers × 16 KV heads × 128 head_dim`، أي ضعف عدد رؤوس KV لكل طبقة مقارنة بـ Llama 3.3 70B (`8 KV heads`). ونتيجة لذلك يضيف الانتقال من 8K إلى 128K نحو **+58.13 GB** من FP16 KV cache، مما يرفع إجمالي INT4 VRAM من **19.26 GB** (يتسع على 24 GB) إلى **77.39 GB** (يتطلب **بطاقة 80 GB**).

### ما هو أكبر نموذج مفتوح الأوزان يتسع على بطاقة RTX 5090 32 GB عند سياق 128K؟
**إجابة مباشرة:** من بين النماذج الرئيسية في مجموعة بياناتنا، يتسع **Qwen3-30B-A3B (MoE)** عند **29.01 GB** (INT4، 128K، FP16 KV) ويتسع **Qwen3-14B** عند **28.77 GB** على بطاقة **32 GB [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة.

---

## 4. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **تأجير GPU للاستدلال وvLLM:** [استدلال LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [استضافة vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تأجير GPU (العربية)](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
