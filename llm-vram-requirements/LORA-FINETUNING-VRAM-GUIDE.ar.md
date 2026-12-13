# دليل VRAM للضبط الدقيق LoRA وQLoRA: اختيار بطاقات 24 GB / 48 GB / 80 GB (2026)

[← العودة إلى بطاقة البيانات بالعربية](./README.ar.md) | [English Version](./LORA-FINETUNING-VRAM-GUIDE.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). يتطلب الضبط الدقيق (*Fine-Tuning*) لنماذج LLM مفتوحة الأوزان ذاكرة VRAM أكبر من الاستدلال لأن التدريب يحفظ **التدرجات وحالات المُحسِّن والتفعيلات** إضافةً إلى أوزان النموذج الأساسي.

**قواعد التقدير العملية:**
- **QLoRA (أوزان 4-bit NF4 + محوّلات LoRA BF16 مع gradient checkpointing):** الميزانية العملية ~**1.4× إلى 1.8× حجم أوزان 4-bit + 4–6 GB** لأطوال سياق `2K–4K`.
- **LoRA (أوزان BF16/FP16 + محوّلات LoRA BF16 مع gradient checkpointing):** الميزانية العملية ~**1.2× إلى 1.4× حجم أوزان 16-bit + 4–8 GB**.

جميع أرقام الأوزان الأساسية أدناه مأخوذة مباشرةً من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`).

---

## 1. أشهر 8 نماذج للضبط الدقيق: اختيار GPU لـ QLoRA مقابل LoRA

| النموذج | المعاملات | أوزان 4-bit (البيانات) | أوزان 16-bit (البيانات) | التكوين الشائع: QLoRA (4-bit) | التكوين الشائع: LoRA (BF16) | صفحة تفاصيل VRAM |
|---|---:|---:|---:|---|---|---|
| **Llama 3.1 8B** | 8.03B | 4.01 GB | 16.06 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-8B** | 8.20B | 4.10 GB | 16.40 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Qwen3-14B** | 14.80B | 7.40 GB | 29.60 GB | 1× RTX 4090 (24 GB) | 1× L40S (48 GB) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Mistral Small 3.1 24B** | 24.00B | 12.00 GB | 48.00 GB | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Gemma 3 27B** | 27.40B | 13.70 GB | 54.80 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Qwen3-32B** | 32.80B | 16.40 GB | 65.60 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | 70.60B | 35.30 GB | 141.20 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B** | 72.70B | 36.35 GB | 145.40 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |

---

## 2. إجابات مباشرة لأسئلة الضبط الدقيق

### هل يمكن ضبط Llama 3.3 70B على بطاقة واحدة بسعة 48 GB أو 80 GB؟
**نعم باستخدام QLoRA (4-bit NF4 + gradient checkpointing + paged 8-bit AdamW):** أوزان 4-bit بحجم `35.30 GB` تعمل على بطاقة **48 GB [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** لسياق قصير (`1K–2K`)، ويُنصح ببطاقة **80 GB ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4))** لسياق `4K–8K`.

### ما بطاقة GPU المطلوبة لضبط Qwen3-32B بـ QLoRA أو LoRA؟
- **QLoRA (4-bit):** الأوزان `16.40 GB` ← تعمل على **1× RTX 5090 (32 GB)** أو **1× L40S (48 GB)**.
- **BF16 LoRA (16-bit):** الأوزان `65.60 GB` ← تعمل على **1× A100 80GB / H100 (80 GB)** مع gradient checkpointing.

---

## 3. الأسعار والتوفّر على CloudGPU

تعتمد CloudGPU **الفوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع دليل LoRA في [/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=dataset&utm_medium=github&utm_campaign=v4)، والأسعار في [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)، والتوفّر في [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*بصيانة **فريق CloudGPU** (`https://cloudgpu.app`).*
