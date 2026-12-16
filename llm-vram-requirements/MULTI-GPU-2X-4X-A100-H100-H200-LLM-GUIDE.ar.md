# دليل بطاقات مراكز البيانات 2× و4× لنماذج LLM: تحجيم A100 / H100 / H200 / B200 (160GB–768GB) (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل عنقود 8× H100 مقابل H200 مقابل B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md) | [مصفوفة توافق Multi-GPU CSV](./open_llm_vram_multi_gpu_fit_matrix.csv)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). لا تتطلب العديد من عمليات نشر LLM الإنتاجية عقدة كاملة بـ 8 بطاقات: **تكوينات مراكز البيانات 2× و4×** (**من 160 GB إلى 768 GB من إجمالي VRAM**) تغطي **91% إلى 100%** من نماذج LLM مفتوحة الأوزان بدقة INT4/FP8—بما في ذلك **DeepSeek-R1/V3 671B بدقة FP8 وسياق 128K (`714.13 GB`) على 4× B200 (768 GB) فقط**.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv` و`open_llm_vram_multi_gpu_fit_matrix.csv`، مستخدم واحد، `إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. كم نموذجاً من أصل 100 نموذج LLM مفتوح الأوزان يناسب فئات 2× و4× لمراكز البيانات؟

| التكوين (إجمالي VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | أبرز ميزة للسعة |
|---|---|---|---|---|
| **2× A100 / 2× H100 80GB (160 GB)** | **91 / 91 / 91** | **90 / 90 / 88** | **84 / 82 / 77** | يشغّل **70B FP16 32K** (`159.26 GB`) و**123B–141B FP8 32K** |
| **2× H200 141GB (282 GB)** | **95 / 95 / 94** | **91 / 91 / 91** | **89 / 89 / 88** | يشغّل **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) و**405B INT4 128K** |
| **4× A100 / 4× H100 80GB (320 GB)** | **95 / 95 / 95** | **91 / 91 / 91** | **90 / 90 / 89** | يشغّل **480B INT4 128K** (`284.00 GB`) و**141B FP16 32K** (`304.10 GB`) |
| **2× B200 192GB (384 GB)** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | يفتح **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) على بطاقتين فقط |
| **4× H200 141GB (564 GB)** | **100 / 100 / 100** | **95 / 95 / 95** | **91 / 91 / 91** | يشغّل **100/100 INT4 128K** (بما يشمل 1T Kimi K2) و**480B FP8 128K** |
| **4× B200 192GB (768 GB)** | **100 / 100 / 100** | **99 / 99 / 99** | **92 / 92 / 91** | يفتح **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) على 4 بطاقات فقط |

---

## 2. قواعد الاختيار السريع (عقد مراكز البيانات TP=2 / TP=4)

- **2× A100 / 2× H100 (160 GB):** خيار مثالي لنماذج **70B FP16** (حتى 32K) و**123B–141B FP8** (حتى 32K).
- **2× H200 (282 GB) أو 4× A100 / 4× H100 (320 GB):** يفتح **Qwen3-235B-A22B FP8 128K** (`271.25 GB`) و**Llama 3.1 405B / Qwen3-Coder-480B INT4 128K**.
- **2× B200 (384 GB):** يشغّل **DeepSeek-R1/V3 671B INT4 128K** (`361.85 GB`) على **بطاقتين فقط** (**99/100** نموذج بدقة INT4).
- **4× H200 (564 GB):** يحقق **100/100 نموذج بدقة INT4 128K** (بما يشمل **Kimi K2 1T MoE** عند `534.58 GB`) و**95/100 بدقة FP8 128K** (حتى 480B).
- **4× B200 (768 GB):** يحقق **99/100 نموذج بدقة FP8 128K**، ويشغّل **DeepSeek-R1/V3 671B FP8 128K** (`714.13 GB`) على نصف عقدة 8-GPU.

---

## 3. روابط النشر والحاسبة

- **استئجار A100 80GB:** [https://cloudgpu.app/ar/rent-a100-80gb](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار H100 80GB:** [https://cloudgpu.app/ar/rent-h100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار H200 141GB:** [https://cloudgpu.app/ar/rent-h200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار B200 192GB:** [https://cloudgpu.app/ar/rent-b200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور الحذف):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توافر البطاقات المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
