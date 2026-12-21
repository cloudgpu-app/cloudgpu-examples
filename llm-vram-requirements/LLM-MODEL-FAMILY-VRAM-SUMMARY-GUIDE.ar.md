# ملخص متطلبات VRAM لنماذج LLM مفتوحة الأوزان حسب عائلة النموذج (100 نموذج، سياق 32K، 2026)

[← العودة إلى README (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM حسب حجم المعلمات](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ar.md) | [ملخص معمارية Dense مقابل MoE](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ar.md)

نحن **فريق CloudGPU** ([https://cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). ما مقدار ذاكرة GPU (VRAM) التي تحتاجها كل عائلة رئيسية من النماذج مفتوحة الأوزان عند **سياق 32K**؟ انطلاقًا من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدول ملخص مشتقًا من 30 صفًا ([`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) / [`.jsonl`](./open_llm_vram_model_family_summary.jsonl)) يغطي **Qwen (24) وDeepSeek (12) وLlama (11) وMistral / Mixtral (11) وGemma (7) وPhi (6) وGLM (4) وGPT-OSS (2) وKimi (1) ونماذج مفتوحة الأوزان أخرى (22)** بدقات FP16 وFP8 وINT4 (`إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`، `concurrency=1`، `FP16 KV cache`).

---

## 1. نطاق VRAM بدقة INT4 / Q4 وتوافق البطاقة الفردية حسب عائلة النموذج (سياق 32K)

| عائلة النموذج | عدد النماذج | أقل VRAM (GB) | الوسيط (GB) | أقصى VRAM (GB) | يناسب 24 GB | يناسب 48 GB | يناسب 80 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** | 24 | 1.63 | 14.73 | 260.75 | **15** | **20** | **22** |
| **DeepSeek** | 12 | 2.66 | 20.49 | 355.42 | **6** | **7** | **8** |
| **Llama** | 11 | 2.65 | 48.06 | 229.38 | **4** | **5** | **9** |
| **Mistral / Mixtral** | 11 | 8.81 | 18.60 | 82.03 | **8** | **9** | **10** |
| **Gemma** | 7 | 2.34 | 16.33 | 30.88 | **5** | **7** | **7** |
| **Phi** | 6 | 7.02 | 14.96 | 27.00 | **5** | **6** | **6** |
| **GLM** | 4 | 7.19 | 41.05 | 198.88 | **2** | **2** | **3** |
| **GPT-OSS** | 2 | 13.53 | 39.05 | 64.57 | **1** | **1** | **2** |
| **Kimi** | 1 | 528.14 | 528.14 | 528.14 | 0 | 0 | 0 |
| **نماذج مفتوحة الأوزان أخرى** | 22 | 4.83 | 10.86 | 51.95 | **15** | **20** | **22** |

---

## 2. إجابات مباشرة لأسئلة VRAM حسب عائلة النموذج

### أي عائلات النماذج مفتوحة الأوزان تعمل بنسبة 100% على بطاقة 48GB أو 80GB واحدة بدقة INT4 عند 32K؟
**إجابة مباشرة:** عند سياق 32K بدقة INT4، تعمل **جميع نماذج Gemma السبعة** (بحد أقصى `30.88 GB`) و**جميع نماذج Phi الستة** (بحد أقصى `27.00 GB`) على **بطاقة 48 GB واحدة** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)). وعلى **بطاقة 80 GB واحدة** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4))، يعمل أيضًا **كلا نموذجي GPT-OSS** (20B و120B، بحد أقصى `64.57 GB`) و**جميع النماذج الـ 22 الأخرى مفتوحة الأوزان** (بحد أقصى `51.95 GB`) بنسبة 100%.

### أي العائلات توفر أوسع خيارات لبطاقة 24GB واحدة (RTX 4090 / RTX 3090)؟
**إجابة مباشرة:** **Qwen** (`15 / 24` نموذجًا يناسب 24 GB عند 32K INT4)، و**النماذج مفتوحة الأوزان الأخرى** (`15 / 22`)، و**Mistral / Mixtral** (`8 / 11`)، و**DeepSeek** (`6 / 12`، خصوصًا إصدارات R1-Distill وLite)، و**Gemma** (`5 / 7`)، و**Phi** (`5 / 6`). أما نماذج MoE الرائدة في DeepSeek وQwen وLlama وGLM وKimi فتتطلب بطاقات 80GB+ أو عناقيد متعددة البطاقات.

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **أدلة تفصيلية حسب العائلة:** [DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ar.md) · [Qwen3](./QWEN3-FAMILY-VRAM-GUIDE.ar.md) · [Llama 3 و4](./LLAMA-3-AND-4-VRAM-GUIDE.ar.md) · [Gemma 3 وMistral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ar.md) · [GPT-OSS](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.ar.md) · [GLM-4.5 وKimi K2](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ar.md)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم الصيانة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
