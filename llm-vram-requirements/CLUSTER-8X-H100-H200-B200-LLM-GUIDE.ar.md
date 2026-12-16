# دليل عنقود 8× H100 مقابل 8× H200 مقابل 8× B200 لنماذج LLM: سعة VRAM والنشر لنماذج 235B–1T مفتوحة الأوزان (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل تعدد البطاقات (2×/4×/8×)](./MULTI-GPU-GUIDE.ar.md) | [دليل H100 مقابل H200 مقابل B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يعتمد تشغيل نماذج LLM مفتوحة الأوزان الضخمة (من 235B إلى 1T معامل) على عقدة واحدة بـ 8 بطاقات GPU على السعة الإجمالية لذاكرة HBM في العقدة: **8× H100 (640 GB)** و**8× H200 (1,128 GB)** و**8× B200 (1,536 GB)**.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`، مستخدم واحد، `إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. كم نموذجاً من أصل 100 نموذج LLM مفتوح الأوزان يناسب كل عنقود 8× GPU؟

| فئة العنقود (إجمالي VRAM) | INT4 / AWQ / GPTQ (8K / 32K / 128K) | FP8 / INT8 (8K / 32K / 128K) | FP16 / BF16 (8K / 32K / 128K) | أبرز ميزة للسعة |
|---|---|---|---|---|
| **8× H100 (640 GB)** | **100 / 100** | **95 / 100** | **91 / 100** | يشغّل جميع الـ 100 نموذج بدقة INT4 128K؛ وحتى 480B بدقة FP8 و235B بدقة FP16 |
| **8× H200 (1,128 GB)** | **100 / 100** | **100 / 100** | **95 / 100** | يحقق **100/100 بدقة FP8 128K** (بما يشمل 671B و1T MoE) + نماذج 355B–480B بدقة FP16 |
| **8× B200 (1,536 GB)** | **100 / 100** | **100 / 100** | **99 / 100** | يشغّل **DeepSeek-R1/V3 671B بدقة FP16/BF16 كاملة عند 128K** على عقدة واحدة |

---

## 2. مصفوفة أحجام نماذج 235B–1T (8× H100 مقابل 8× H200 مقابل 8× B200)

| النموذج | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 32K (GB) | FP16 128K (GB) | أقل عقدة 8× (FP8 / FP16) | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|---|
| **Qwen3-235B-A22B (MoE)** | **147.88** | **253.62** | **271.25** | **500.38** | **518.00** | 8× H100 / 8× H100 | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | **233.38** | **385.25** | **419.75** | **758.00** | **792.50** | 8× H100 / 8× H200 | [glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | **235.00** | **427.00** | **445.00** | **847.00** | **865.00** | 8× H100 / 8× H200 | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **276.62** | **442.00** | **489.25** | **867.25** | **914.50** | 8× H100 / 8× H200 | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **284.00** | **512.75** | **536.00** | **1,016.75** | **1,040.00** | 8× H100 / 8× H200 | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-V3 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Kimi K2 (1T MoE)** | **534.58** | **1,053.14** | **1,059.58** | 2,103.14 | 2,109.58 | 8× H200 / متعدد العقد | [kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. قواعد الاختيار السريع (عقدة واحدة TP=8)

- **اختر 8× H100 (640 GB)** لتشغيل **INT4/AWQ** لأي نموذج حتى 1T، أو **FP8** حتى 480B (Llama 3.1 405B، Llama 4 Maverick، Qwen3-Coder-480B-A35B)، أو **FP16** حتى 235B (Qwen3-235B-A22B).
- **اختر 8× H200 (1,128 GB)** لتشغيل **DeepSeek-R1/V3 (671B)** أو **Kimi K2 (1T)** بدقة **FP8 الأصلية وسياق 128K** على عقدة واحدة، أو تشغيل Llama 3.1 405B وLlama 4 Maverick وQwen3-Coder-480B-A35B بدقة **FP16/BF16 كاملة**.
- **اختر 8× B200 (1,536 GB)** لتشغيل **DeepSeek-R1/V3 (671B) بدقة FP16/BF16 كاملة وسياق 128K** (1,418.68 GB)، أو عند الحاجة إلى **أكثر من 470 GB هامشاً لذاكرة KV Cache** للطلبات المتزامنة العالية على نماذج **FP8 671B–1T**.

---

## 4. روابط النشر والحاسبة

- **استئجار H100 80GB:** [https://cloudgpu.app/ar/rent-h100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار H200 141GB:** [https://cloudgpu.app/ar/rent-h200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار B200 192GB:** [https://cloudgpu.app/ar/rent-b200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور الحذف):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توافر البطاقات المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
