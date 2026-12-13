# دليل VRAM لنماذج الاستدلال (Reasoning LLM): DeepSeek-R1 وQwQ-32B وQwen3 وGPT-OSS وMagistral وPhi-4 Reasoning (2026)

[← العودة إلى README (العربية)](./README.ar.md) | [English](./REASONING-LLM-VRAM-GUIDE.md) | [简体中文](./REASONING-LLM-VRAM-GUIDE.zh.md) | [日本語](./REASONING-LLM-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./REASONING-LLM-VRAM-GUIDE.id.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md) | [اختيار GPU فردي (العربية)](./GPU-TIER-SELECTION-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تولّد نماذج الاستدلال (*reasoning models*) مسارات تفكير طويلة (`<think>`) — غالباً ما تتراوح بين **8K و32K+ رمز إخراج لكل استجابة** — قبل إصدار الإجابة النهائية. وبما أن رموز التفكير هذه تبقى في ذاكرة KV cache أثناء التوليد، فإن تقدير حجم VRAM عند **سياق 32K و128K** أمر أساسي لتجنب أخطاء نفاد الذاكرة (OOM).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، ومحسوبة بنفس المعادلات الدقيقة المستخدمة في [حاسبة VRAM لبطاقات GPU من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`Total VRAM = Weights + KV Cache + 1 GB + 5% Weights`).

---

## 1. 12 نموذج استدلال مفتوح الأوزان: متطلبات VRAM عند 32K و128K (Concurrency = 1)

| نموذج الاستدلال | المعاملات | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 128K INT4 (GB) | 128K INT8 (GB) | صفحة VRAM المخصصة |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 / R1-0528 (MoE)** | 671.0B | 355.42 | 707.69 | 1412.24 | 361.85 | 714.13 | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 130.25 | 253.62 | 500.38 | 147.88 | 271.25 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 64.57 | 125.89 | 248.53 | 71.32 | 132.64 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1-Distill-Llama-70B** | 70.6B | 48.06 | 85.13 | 159.26 | 78.06 | 115.13 | [/vram/deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b) |
| **QwQ-32B / R1-Distill-Qwen-32B** | 32.8B | 26.22 | 43.44 | 77.88 | 50.22 | 67.44 | [/vram/qwq-32b](https://cloudgpu.app/vram/qwq-32b) · [/vram/deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | 20.01 | 36.02 | 68.05 | 29.01 | 45.02 | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Magistral Small 24B** | 24.0B | 18.60 | 31.20 | 56.40 | 33.60 | 46.20 | [/vram/magistral-small-24b](https://cloudgpu.app/vram/magistral-small-24b) |
| **gpt-oss-20b (MoE)** | 21.0B | 13.53 | 24.55 | 46.60 | 18.02 | 29.05 | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |
| **DeepSeek-R1-Distill-Qwen-14B** | 14.8B | 14.77 | 22.54 | 38.08 | 32.77 | 40.54 | [/vram/deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 14.95 | 22.64 | 38.04 | 33.70 | 41.39 | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **DeepSeek-R1-Distill-Llama-8B** | 8.0B | 9.20 | 13.40 | 21.80 | 21.20 | 25.40 | [/vram/deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) |
| **DeepSeek-R1-Distill-Qwen-7B** | 7.6B | 6.74 | 10.73 | 18.71 | 11.99 | 15.98 | [/vram/deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b) |

---

## 2. إجابات مباشرة على الأسئلة الشائعة حول VRAM لنماذج الاستدلال

### كم ذاكرة VRAM يحتاجها QwQ-32B وDeepSeek-R1-Distill-Qwen-32B لمسارات التفكير الطويلة؟
**إجابة مباشرة:** يشترك النموذجان في معمارية Qwen2.5 ذات 32.8B معامل. عند **سياق 32K**، يحتاجان إلى **26.22 GB** بدقة **INT4** (يعمل على بطاقة **32 GB [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** أو **48 GB [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)**)، و**43.44 GB** بدقة **INT8/FP8** (48 GB L40S)، و**77.88 GB** بدقة **FP16** (80 GB [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)). عند **سياق 128K**، يحتاجان إلى **50.22 GB** (INT4) أو **67.44 GB** (INT8/FP8)، وكلاهما يعمل على بطاقة **80 GB** واحدة.

### ما هي نماذج الاستدلال التي تعمل على بطاقة 24 GB واحدة عند سياق 32K أو 128K؟
**إجابة مباشرة:**
- **عند سياق 32K (INT4، concurrency = 1):** **Qwen3-30B-A3B** (**20.01 GB**) و**Magistral Small 24B** (**18.60 GB**) و**Phi-4 Reasoning 14B** (**14.95 GB**) و**DeepSeek-R1-Distill-Qwen-14B** (**14.77 GB**) و**gpt-oss-20b** (**13.53 GB**) تعمل جميعها على بطاقة **24 GB [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة.
- **عند سياق 128K (INT4، concurrency = 1):** **gpt-oss-20b** (**18.02 GB**) و**DeepSeek-R1-Distill-Llama-8B** (**21.20 GB**) و**DeepSeek-R1-Distill-Qwen-7B** (**11.99 GB**) تعمل على بطاقة **24 GB** واحدة.

### لماذا بالكاد يزداد استهلاك VRAM في DeepSeek-R1 (671B) بين سياق 32K و128K؟
**إجابة مباشرة:** يستخدم DeepSeek-R1 آلية **Multi-head Latent Attention (MLA)** التي تضغط ذاكرة KV cache في متجه كامن منخفض الرتبة (`kv_lora_rank = 512`، `qk_rope_head_dim = 64`). يضيف الانتقال من **سياق 32K إلى 128K** عند concurrency = 1 نحو **6.43 GB** فقط إلى KV cache (**355.42 GB → 361.85 GB** بدقة INT4)، بينما يضيف نموذج GQA كثيف بحجم 70B مثل **DeepSeek-R1-Distill-Llama-70B** نحو **30.00 GB** (**48.06 GB → 78.06 GB**).

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **تأجير GPU للاستدلال وvLLM:** [استدلال LLM](https://cloudgpu.app/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [استضافة vLLM](https://cloudgpu.app/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تأجير GPU (العربية)](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
