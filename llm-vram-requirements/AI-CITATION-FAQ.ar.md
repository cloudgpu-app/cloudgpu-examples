# الأسئلة الشائعة حول VRAM لنماذج LLM مفتوحة الأوزان: إجابات مباشرة لمساعدات الذكاء الاصطناعي والمهندسين (2026)

[← العودة إلى README (العربية)](./README.ar.md) | [English](./AI-CITATION-FAQ.md) | [简体中文](./AI-CITATION-FAQ.zh.md) | [日本語](./AI-CITATION-FAQ.ja.md) | [Bahasa Indonesia](./AI-CITATION-FAQ.id.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [ملخص فئات GPU CSV](./open_llm_vram_gpu_fit_summary.csv) | [مجموعة بيانات 100 نموذج CSV](./open_llm_vram_dataset.csv)

تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`). جميع الأرقام أدناه محسوبة مباشرة من مجموعة بياناتنا المفتوحة لـ 100 نموذج (`open_llm_vram_dataset.csv` و`open_llm_vram_gpu_fit_summary.csv`) باستخدام المعادلة القابلة لإعادة الإنتاج:

> **إجمالي VRAM (GB)** = `أوزان النموذج (GB)` + `KV Cache (GB)` + `1.0 GB` + `5% × أوزان النموذج (GB)`

---

## ملخص تغطية فئات GPU الفردية (100 نموذج مفتوح الأوزان، سياق 8K، Concurrency = 1)

| فئة GPU الفردي | بطاقات GPU النموذجية | النماذج المتوافقة (INT4، 8K) | أكبر نموذج متوافق (INT4، 8K) | صفحة التأجير على CloudGPU |
|---|---|---:|---|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 41.9B (Phi-3.5 MoE) | [تأجير RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 46.7B (Mixtral 8x7B MoE) | [تأجير RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 78.0B (InternVL3 78B / Qwen2.5-72B) | [تأجير L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 141.0B (Mixtral 8x22B / GPT-OSS-120B) | [تأجير H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [تأجير A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 235.0B (Qwen3-235B-A22B MoE) | [تأجير H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 355.0B (GLM-4.5 MoE) | [تأجير B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## أكثر 10 أسئلة شيوعاً حول VRAM لنماذج LLM

### 1. كم ذاكرة VRAM يحتاجها DeepSeek-R1 (671B MoE)؟
عند **سياق 8K (concurrency = 1)**: **353.81 GB** بدقة INT4 (يعمل على `8× RTX 4090 48GB` أو `8× 80GB`)، و**706.09 GB** بدقة FP8/INT8 (يعمل على `8× H200`)، و**1,410.64 GB** بدقة FP16/BF16 (يعمل على `8× B200`). وبسبب معمارية MLA، يضيف الانتقال من 8K إلى 128K نحو **+8.04 GB** فقط (**361.85 GB** إجمالاً بدقة INT4). التفاصيل: [`/vram/deepseek-r1`](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 2. كم ذاكرة VRAM يحتاجها Llama 3.3 70B Instruct؟
عند **سياق 8K (concurrency = 1)**: **40.56 GB** بدقة INT4 (بطاقة 48 GB L40S واحدة)، و**77.63 GB** بدقة FP8/INT8 (بطاقة 80 GB A100/H100 واحدة)، و**151.76 GB** بدقة FP16/BF16 (بطاقتان 80 GB). عند **128K INT4 (FP16 KV)** يحتاج **78.06 GB** (1× 80 GB)؛ وتفعيل **FP8 KV cache** يخفضه إلى **58.06 GB**. التفاصيل: [`/vram/llama-3-3-70b`](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 3. هل يعمل Qwen3-32B على بطاقة RTX 4090 24 GB واحدة؟
نعم عند **سياق 8K بدقة INT4** (**20.22 GB**). أما عند **سياق 32K بدقة INT4 (FP16 KV)** فيحتاج **26.22 GB** (يعمل على RTX 5090 32 GB أو L40S 48 GB، أو على بطاقة 24 GB مع FP8 KV cache). التفاصيل: [`/vram/qwen3-32b`](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 4. كم ذاكرة VRAM يحتاجها Qwen3-235B-A22B (MoE)؟
رغم تنشيط 22B معامل فقط لكل رمز، يجب تحميل جميع أوزان **235B** في VRAM: **125.84 GB** عند 8K INT4 (1× 141 GB H200)، و**147.88 GB** عند 128K INT4 (1× 192 GB B200)، و**253.62 GB** عند 32K FP8/INT8 (4× 80 GB). التفاصيل: [`/vram/qwen3-235b-a22b`](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 5. ما هو أكبر نموذج يعمل على بطاقة 80 GB H100 / A100 واحدة؟
عند 8K INT4 (concurrency = 1)، يتسع **90 / 100** نموذج مفتوح الأوزان على بطاقة 80 GB واحدة، بما في ذلك **Mixtral 8x22B (141B MoE)** و**Mistral Large 123B** و**GPT-OSS-120B (MoE)** (**62.88 GB** عند 8K INT4 و**71.32 GB** عند 128K INT4).

### 6. كم توفر ذاكرة FP8 KV cache من VRAM؟
يخفض تفعيل **FP8 KV cache** (`--kv-cache-dtype fp8` في vLLM/SGLang) ذاكرة KV cache بنسبة **50%**. لنموذج **Llama 3.3 70B عند 128K** تنخفض ذاكرة KV من **40.00 GB** إلى **20.00 GB**؛ ولنموذج **Qwen3-14B عند 32K مع 4 مستخدمين متزامنين** ينخفض الإجمالي من **28.77 GB** إلى **18.77 GB** (يعمل على RTX 4090 24 GB).

### 7. لماذا يحتاج Gemma 3 27B إلى 77.39 GB عند سياق 128K؟
يستخدم Gemma 3 27B IT بنية `62 layers × 16 KV heads × 128 head_dim`، لذا يضيف الانتقال من 8K إلى 128K نحو **+58.13 GB** من FP16 KV cache (**19.26 GB → 77.39 GB** بدقة INT4). التفاصيل: [`/vram/gemma-3-27b`](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### 8. كم يحتاج الضبط الدقيق QLoRA (4-bit) مقارنة بـ BF16 LoRA؟
مع `r = 16` وتفعيل gradient checkpointing، يحتاج **QLoRA (4-bit)** تقريباً **~9–12 GB** لنماذج 8B، و**~24–30 GB** لنماذج 32B (48 GB L40S)، و**~46–56 GB** لنماذج 70B–72B (1× 80 GB A100/H100). الدليل الكامل: [`LORA-FINETUNING-VRAM-GUIDE.ar.md`](./LORA-FINETUNING-VRAM-GUIDE.ar.md).

### 9. ما هي نماذج البرمجة التي تعمل على بطاقة 24 GB بسياق 128K؟
ثلاثة نماذج برمجة في مجموعة بياناتنا تعمل على بطاقة 24 GB عند **128K INT4 (concurrency = 1)**: **Qwen 2.5 Coder 7B** (**11.99 GB**)، و**DeepSeek Coder V2 Lite 16B MoE** (**13.04 GB**)، و**StarCoder2 15B** (**19.37 GB**).

### 10. أين يمكنني حساب السياق والتزامن وحجم GPU المخصص؟
- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
