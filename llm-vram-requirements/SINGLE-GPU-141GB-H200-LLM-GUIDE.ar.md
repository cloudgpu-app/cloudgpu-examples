# دليل نماذج LLM على بطاقة H200 141GB فردية: سعة 70B–235B والسياق الطويل (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة GPU VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل بطاقة 80GB الفردية](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ar.md) | [H100 مقابل H200 مقابل B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app/ar/rent-gpu`). توفر بطاقة **NVIDIA H200 141GB** واحدة سعة **141 GB من ذاكرة HBM3e VRAM** ونوى **FP8 Tensor Cores** الأصلية، مما يتيح تشغيل **نماذج 70B–72B بدقة FP8 وسياق 128K**، و**نماذج 109B–123B بدقة FP8**، و**Qwen3-235B-A22B بدقة INT4** على **بطاقة GPU واحدة (1× GPU)** دون حمل التوازي التنسوري متعدد البطاقات.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** لدينا (`open_llm_vram_dataset.csv`، مستخدم واحد، `إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. كم نموذجًا من أصل 100 نموذج LLM مفتوح الأوزان يعمل على 1× 141GB H200؟

| الدقة | سياق 8K (≤ 141 GB) | سياق 32K (≤ 141 GB) | سياق 128K (≤ 141 GB) | الزيادة مقابل 1× 80GB (128K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **91 / 100** | **91 / 100** | **90 / 100** | +5 نماذج |
| **FP8 / INT8 (8-bit)** | **89 / 100** | **88 / 100** | **88 / 100** | +13 نموذجًا |
| **FP16 / BF16 (16-bit)** | **77 / 100** | **77 / 100** | **77 / 100** | +17 نموذجًا |

---

## 2. نماذج 70B–235B التمثيلية المتاحة على 1× 141GB H200

| النموذج | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP8 128K (GB) | ملخص الملاءمة على 1× 141GB H200 | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | **85.13** | **115.13** | يناسب FP8 حتى 128K على 1× H200 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | **87.34** | **117.34** | يناسب FP8 حتى 128K على 1× H200 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | **139.45** | يناسب FP8 حتى 128K (هامش ضيق) على 1× H200 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | 141.15 | 174.15 | يناسب FP8 8K وINT4 32K على 1× H200 (يناسب FP8 32K بطاقة 1× 192GB B200) | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | 150.80 | 156.05 | 177.05 | يناسب INT4 8K و32K على 1× H200 (يناسب FP8 بطاقة 1× 192GB B200) | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | 249.22 | 253.62 | 271.25 | يناسب INT4 8K و32K على 1× H200 (يناسب FP8 بطاقتي 2× H200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. روابط النشر والحاسبة

- **استئجار H200 141GB:** [https://cloudgpu.app/ar/rent-h200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة GPU VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم الصيانة بواسطة **فريق CloudGPU** (`https://cloudgpu.app/ar/rent-gpu`).*
