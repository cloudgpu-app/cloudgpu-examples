# دليل VRAM لتكميم نماذج LLM مفتوحة الأوزان: FP16 مقابل INT8 مقابل INT4 (2026)

[← العودة إلى بطاقة البيانات بالعربية](./README.ar.md) | [English Version](./QUANTIZATION-VRAM-GUIDE.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). يلخص هذا الدليل كيف يخفض تكميم الأوزان (**FP16/BF16 16-bit** مقابل **FP8/INT8 8-bit** مقابل **INT4/AWQ/GPTQ/Q4 4-bit**) متطلبات ذاكرة GPU (VRAM) ويوسّع عدد النماذج التي تعمل على بطاقة فردية بسعة 24 GB / 48 GB / 80 GB، اعتماداً على **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`).

---

## 1. لماذا لا يخفض تكميم INT4 إجمالي VRAM بنسبة 75%؟

تعتمد جميع الأرقام على نفس معادلة [حاسبة VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):

$$\text{Total VRAM (GB)} = \underbrace{\frac{\text{Params} \times \text{Bits}}{8}}_{\text{Weights}} + \text{KV Cache} + \underbrace{1.0 + 0.05 \times \text{Weights}}_{\text{Runtime Overhead}}$$

- **الأوزان** تنخفض خطياً مع عدد البتات (INT8 = 50% من FP16؛ INT4 = 25% من FP16).
- **ذاكرة KV Cache** تبقى **ثابتة** عند تكميم الأوزان فقط.
- **حمل التشغيل** (`1.0 GB + 5% × الأوزان`) ينخفض مع الأوزان لكنه يحتفظ بحد أدنى قدره `1.0 GB`.

---

## 2. عدد النماذج (من 100 نموذج) التي تعمل على 24 GB / 48 GB / 80 GB (سياق 32K، Concurrency = 1)

| الدقة | ≤ 24 GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | ≤ 48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | ≤ 80 GB ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 35 / 100 | 52 / 100 | 73 / 100 |
| **FP8 / INT8 (8-bit)** | 49 / 100 (+14) | 75 / 100 (+23) | 77 / 100 (+4) |
| **INT4 / AWQ / GPTQ / Q4 (4-bit)** | 61 / 100 (+26 vs FP16) | 77 / 100 (+25 vs FP16) | 89 / 100 (+16 vs FP16) |

---

## 3. مقارنة FP16 مقابل INT8 مقابل INT4 لـ 10 نماذج شائعة (سياق 32K، Concurrency = 1)

| النموذج | المعاملات | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / AWQ / Q4 (GB) | KV Cache (32K) | الوفر FP16 → INT4 | صفحة تفاصيل VRAM |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1** | 671.0B | 1,412.24 | 707.69 | 355.42 | 2.14 GB | 1,056.82 GB (74.8%) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B Instruct** | 405.0B | 867.25 | 442.00 | 229.38 | 15.75 GB | 637.87 GB (73.6%) | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 500.38 | 253.62 | 130.25 | 5.88 GB | 370.13 GB (74.0%) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 248.53 | 125.89 | 64.57 | 2.25 GB | 183.96 GB (74.0%) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B Instruct** | 70.6B | 159.26 | 85.13 | 48.06 | 10.00 GB | 111.20 GB (69.8%) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 32.8B | 77.88 | 43.44 | 26.22 | 8.00 GB | 51.66 GB (66.3%) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 27.4B | 74.04 | 45.27 | 30.88 | 15.50 GB | 43.16 GB (58.3%) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Mistral Small 3.1 24B** | 24.0B | 56.40 | 31.20 | 18.60 | 5.00 GB | 37.80 GB (67.0%) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 14.8B | 37.08 | 21.54 | 13.77 | 5.00 GB | 23.31 GB (62.9%) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 8.03B | 21.86 | 13.43 | 9.22 | 4.00 GB | 12.64 GB (57.8%) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |

---

## 4. إجابات مباشرة لأسئلة التكميم الشائعة

### هل يعمل Llama 3.3 70B INT4 على بطاقة واحدة بسعة 48 GB؟
**عند 8K: نعم (40.56 GB). عند 32K: يتجاوز 48 GB بـ 0.06 GB (48.06 GB).** فعّل FP8 KV Cache أو خفّض السياق قليلاً، أو استخدم بطاقة 80 GB ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

### هل يعمل Qwen3-32B INT4 أو Gemma 3 27B INT4 على بطاقة RTX 4090 (24 GB)؟
**عند 8K: يعمل كلاهما** (20.22 GB و19.26 GB). **عند 32K: يتجاوز كلاهما 24 GB** (26.22 GB و30.88 GB) ويتطلبان RTX 5090 (32 GB) أو L40S (48 GB).

### أي نموذج بحجم 100B+ يعمل على بطاقة 80 GB واحدة بدقة INT4؟
**GPT-OSS-120B (116.8B MoE) يحتاج 64.57 GB فقط عند INT4 @ 32K**، مع هامش 15.43 GB على بطاقة 80 GB واحدة (A100 80GB / H100).

---

## 5. الأسعار والتوفّر على CloudGPU

تعتمد CloudGPU **الفوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع الأسعار الحالية في [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) والتوفّر الفعلي في [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*بصيانة **فريق CloudGPU** (`https://cloudgpu.app`).*
