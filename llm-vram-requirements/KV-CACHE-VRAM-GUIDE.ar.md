# دليل حساب ذاكرة KV Cache وتوفير FP8 KV: مقارنة GQA مقابل MLA (2026)

[← العودة إلى بطاقة البيانات بالعربية](./README.ar.md) | [English Version](./KV-CACHE-VRAM-GUIDE.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). عند تشغيل نماذج LLM بسياق طويل (32K–128K) أو بتوازي متعدد، تصبح ذاكرة **KV Cache** غالباً عنق الزجاجة قبل أوزان النموذج نفسها.

جميع الأرقام أدناه مأخوذة مباشرةً من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_concurrency_fp8kv.csv` و`model_architecture_index.csv`)، وبنفس معادلة [حاسبة VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## 1. معادلة KV Cache: معمارية GQA (93 نموذجاً) مقابل MLA (7 نماذج)

- **GQA:** `KV Cache (bytes) = 2 × Layers × KV_Heads × Head_Dim × Context × Concurrency × Bytes_per_Element`
- **MLA:** `KV Cache (bytes) = Layers × (kv_lora_rank + qk_rope_head_dim) × Context × Concurrency × Bytes_per_Element`
- **دقة KV:** `FP16/BF16 KV` = **2 بايت**؛ `FP8 KV` (`--kv-cache-dtype fp8` في vLLM/SGLang) = **1 بايت** (يخفض ذاكرة KV Cache بنسبة **50%**).

---

## 2. مقارنة FP16 KV مقابل FP8 KV لـ 10 نماذج شائعة (أوزان INT4، Concurrency = 4)

| النموذج | معمارية KV | السياق | الأوزان (GB) | FP16 KV (GB) | FP8 KV (GB) | الوفر FP8 (GB) | الإجمالي (FP16 KV) | الإجمالي (FP8 KV) | صفحة تفاصيل VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemma 3 27B IT** | GQA (62L, 16 KV) | 32K | 13.70 | 62.00 | 31.00 | **31.00** | 77.39 GB | **46.39 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Gemma 3 27B IT** | GQA (62L, 16 KV) | 128K | 13.70 | 248.00 | 124.00 | **124.00** | 263.38 GB | **139.38 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KV) | 32K | 35.30 | 40.00 | 20.00 | **20.00** | 78.06 GB | **58.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B Instruct** | GQA (80L, 8 KV) | 128K | 35.30 | 160.00 | 80.00 | **80.00** | 198.06 GB | **118.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | GQA (64L, 8 KV) | 32K | 16.40 | 32.00 | 16.00 | **16.00** | 50.22 GB | **34.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | GQA (64L, 8 KV) | 128K | 16.40 | 128.00 | 64.00 | **64.00** | 146.22 GB | **82.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94L, 4 KV) | 32K | 117.50 | 23.50 | 11.75 | **11.75** | 147.88 GB | **136.12 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | GQA (40L, 8 KV) | 32K | 12.00 | 20.00 | 10.00 | **10.00** | 33.60 GB | **23.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Llama 3.1 8B Instruct** | GQA (32L, 8 KV) | 32K | 4.01 | 16.00 | 8.00 | **8.00** | 21.22 GB | **13.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48L, 4 KV) | 32K | 15.25 | 12.00 | 6.00 | **6.00** | 29.01 GB | **23.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | GQA (36L, 8 KV, hd=64) | 32K | 58.40 | 9.00 | 4.50 | **4.50** | 71.32 GB | **66.82 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | MLA (61L, 512+64) | 128K | 335.50 | 34.31 | 17.16 | **17.15** | 387.59 GB | **370.43 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Kimi K2 (1T MoE)** | MLA (61L, 512+64) | 128K | 500.00 | 34.31 | 17.16 | **17.15** | 560.31 GB | **543.16 GB** | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |

---

## 3. إجابات مباشرة لأسئلة KV Cache

### لماذا يستهلك DeepSeek-R1 (671B) ذاكرة KV Cache أقل من Llama 3.3 (70B)؟
يستخدم DeepSeek-R1 معمارية **MLA**، لذا عند 128K وتوازي 4 يحتاج فقط **34.31 GB** (أو **17.16 GB** بـ FP8 KV)، مقارنة بـ **160.00 GB** لنموذج Llama 3.3 70B.

### متى يتيح FP8 KV Cache النزول إلى فئة GPU أقل؟
- **Mistral Small 3.1 24B (INT4، 32K، c=4):** ينخفض من **33.60 GB** إلى **23.60 GB** ← يعمل على بطاقة **24 GB [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة.
- **Gemma 3 27B IT (INT4، 32K، c=4):** ينخفض من **77.39 GB** إلى **46.39 GB** ← يعمل على بطاقة **48 GB [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** واحدة.

---

## 4. الأسعار والتوفّر على CloudGPU

تعتمد CloudGPU **الفوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع الأسعار الحالية في [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) والتوفّر الفعلي في [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*بصيانة **فريق CloudGPU** (`https://cloudgpu.app`).*
