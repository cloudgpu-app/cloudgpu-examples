# مقارنة VRAM لنماذج LLM المفتوحة الرئيسية: DeepSeek-R1 مقابل Qwen3-235B مقابل Llama 3.3 70B مقابل Gemma 3 27B (2026)

[← العودة إلى README مجموعة البيانات (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [الأسئلة الشائعة FAQ (العربية)](./AI-CITATION-FAQ.ar.md) | [التوازي التنسوري TP (العربية)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تحتاج الفرق الهندسية التي تقارن نماذج LLM مفتوحة الأوزان الشائعة إلى جدول مقارنة مباشر لمتطلبات VRAM عبر أطوال السياق **8K** و**32K** و**128K** قبل اختيار فئة GPU.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بياناتنا لـ 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`، concurrency = 1) وفق المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. جدول مقارنة VRAM جنبًا إلى جنب (INT4 / FP8 / FP16 × 8K / 32K / 128K)

| النموذج (المعمارية) | الدقة | سياق 8K (GB) | سياق 32K (GB) | سياق 128K (GB) | تكوين GPU المبدئي (8K → 128K) | صفحة VRAM للنموذج |
|---|---|---|---|---|---|---|
| **Gemma 3 27B** (Dense, GQA) | INT4 / Q4 | **19.26** | **30.88** | **77.39** | 1× 24GB → 1× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP8 / INT8 | **33.64** | **45.27** | **91.77** | 1× 48GB → 1× 141GB / 2× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** (Dense, GQA) | FP16 / BF16 | **62.41** | **74.04** | **120.54** | 1× 80GB → 1× 141GB / 2× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | INT4 / Q4 | **40.56** | **48.06** | **78.06** | 1× 48GB → 1× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP8 / INT8 | **77.63** | **85.13** | **115.13** | 1× 80GB → 1× 141GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** (Dense, GQA) | FP16 / BF16 | **151.76** | **159.26** | **189.26** | 1× 192GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | INT4 / Q4 | **125.84** | **130.25** | **147.88** | 1× 141GB / 2× 80GB → 1× 192GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP8 / INT8 | **249.22** | **253.62** | **271.25** | 2× 141GB / 4× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** (MoE) | FP16 / BF16 | **495.97** | **500.38** | **518.00** | 4× 141GB / 8× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | INT4 / Q4 | **353.81** | **355.42** | **361.85** | 2× 192GB / 4× 141GB / 8× 48GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP8 / INT8 | **706.09** | **707.69** | **714.13** | 4× 192GB / 8× 141GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B** (MoE, MLA) | FP16 / BF16 | **1,410.64** | **1,412.24** | **1,418.68** | 8× 192GB (B200) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. خلاصات معمارية أساسية

- **توسّع السياق يختلف بشكل كبير حسب معمارية KV:** الانتقال من 8K إلى 128K يضيف **+58.13 GB** إلى Gemma 3 27B و**+37.50 GB** إلى Llama 3.3 70B، بينما يضيف DeepSeek-R1 (معمارية MLA) فقط **+8.04 GB** لنفس الزيادة البالغة 120K رمز.
- **نقاط التوافق لبطاقة GPU واحدة:**
  - **24 GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** نموذج Gemma 3 27B INT4 عند 8K (**19.26 GB**).
  - **48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** نموذج Llama 3.3 70B INT4 عند 8K (**40.56 GB**) أو Gemma 3 27B FP8 عند 32K (**45.27 GB**).
  - **80 GB ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** نموذج Llama 3.3 70B FP8 عند 8K (**77.63 GB**) أو INT4 عند 128K (**78.06 GB**).
  - **141 GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** تشغيل Qwen3-235B-A22B INT4 حتى 32K (**130.25 GB**) على بطاقة واحدة.
  - **192 GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)):** تشغيل Llama 3.3 70B FP16 عند 128K (**189.26 GB**) أو Qwen3-235B-A22B INT4 عند 128K (**147.88 GB**) على بطاقة واحدة.

---

## 3. تحقق من عبء عملك الدقيق

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار وتُحدّث بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
