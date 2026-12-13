# دليل VRAM لنماذج MoE (خليط الخبراء) وخرافة "المعاملات النشطة" (2026)

[← العودة إلى بطاقة البيانات بالعربية](./README.ar.md) | [English Version](./MOE-VRAM-GUIDE.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). أكثر خطأ شائع عند نشر نماذج MoE (*Mixture-of-Experts*) هو حساب ذاكرة VRAM بناءً على **المعاملات النشطة** (*Active Parameters*) بدلاً من **إجمالي المعاملات** (*Total Parameters*).

**الخلاصة:** **المعاملات النشطة تحدد سرعة الحساب والاستدلال، بينما إجمالي المعاملات يحدد حجم ذاكرة VRAM المطلوبة.** لأن الموجّه (*Router*) قد يرسل أي رمز إلى أي خبير، يتطلب الاستدلال الكامل على GPU تحميل **جميع أوزان الخبراء في VRAM**.

جميع الأرقام أدناه مأخوذة مباشرةً من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`، سياق `32K`، `concurrency = 1`، FP16 KV Cache)، وبنفس معادلة [حاسبة VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## 1. مصفوفة VRAM لـ 12 نموذج MoE مفتوح الأوزان (سياق 32K، Concurrency = 1)

| نموذج MoE | إجمالي المعاملات | معمارية KV | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / Q4 (GB) | توصية GPU لـ INT4 @ 32K | صفحة تفاصيل VRAM |
|---|---:|---|---:|---:|---:|---|---|
| **Kimi K2 (1T MoE)** | 1000.0B | MLA | 2,103.14 | 1,053.14 | **528.14** | 4× B200 (768 GB) / 8× H100 (640 GB) | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |
| **DeepSeek-R1 (671B MoE)** | 671.0B | MLA | 1,412.24 | 707.69 | **355.42** | 2× B200 (384 GB) / 8× RTX 4090 48GB (384 GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 4 Maverick (17B×128E)** | 400.0B | GQA | 847.00 | 427.00 | **217.00** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **GLM-4.5 (355B MoE)** | 355.0B | GQA | 758.00 | 385.25 | **198.88** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | GQA | 500.38 | 253.62 | **130.25** | 1× H200 (141 GB) / 2× H100 (160 GB) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mixtral 8x22B Instruct** | 141.0B | GQA | 304.10 | 156.05 | **82.03** | 1× H200 (141 GB) / 2× L40S (96 GB) | [/vram/mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | GQA | 248.53 | 125.89 | **64.57** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 4 Scout (17B×16E)** | 109.0B | GQA | 235.90 | 121.45 | **64.22** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **GLM-4.5-Air (106B MoE)** | 106.0B | GQA | 229.35 | 118.05 | **62.40** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/glm-4-5-air](https://cloudgpu.app/vram/glm-4-5-air) |
| **Mixtral 8x7B Instruct** | 46.7B | GQA | 103.07 | 54.04 | **29.52** | 1× RTX 5090 (32 GB) / 1× L40S (48 GB) | [/vram/mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | GQA | 68.05 | 36.02 | **20.01** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **gpt-oss-20b (MoE)** | 21.0B | GQA | 46.60 | 24.55 | **13.53** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |

---

## 2. إجابات مباشرة لأسئلة MoE الشائعة

### لماذا يحتاج Qwen3-30B-A3B إلى 20.01 GB VRAM بدقة INT4 رغم أنه ينشّط 3B معاملات فقط؟
لأن جميع الـ **30.5B معاملات** يجب أن تبقى في الذاكرة: `15.25 GB` أوزان + `3.00 GB` KV Cache + `1.76 GB` حمل تشغيل = **20.01 GB** (يعمل على بطاقة [RTX 4090 24 GB](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) واحدة).

### هل يعمل Qwen3-235B-A22B على بطاقة GPU واحدة؟
نعم. عند **INT4 @ 32K** يحتاج **130.25 GB**، وهو ما يتسع لبطاقة **141 GB H200** أو **192 GB B200** واحدة، أو **2× H100 (160 GB)**.

### لماذا يبلغ KV Cache لنموذج DeepSeek-R1 (671B) عند 32K نحو 2.14 GB فقط؟
يعتمد DeepSeek-R1 على معمارية **MLA (*Multi-Head Latent Attention*)** التي تضغط KV Cache في متجهات كامنة منخفضة الأبعاد، لكن الأوزان تبقى الجزء الأكبر: **355.42 GB** (INT4) و**707.69 GB** (FP8) و**1,412.24 GB** (FP16).

---

## 3. الأسعار والتوفّر على CloudGPU

تعتمد CloudGPU **الفوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع الأسعار الحالية في [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) والتوفّر الفعلي في [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*بصيانة **فريق CloudGPU** (`https://cloudgpu.app`).*
