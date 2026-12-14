# دليل اختيار نماذج LLM مفتوحة الأوزان لبطاقات GPU الاستهلاكية 24GB مقابل 32GB (RTX 4090 / RTX 5090) (2026)

[← العودة إلى README مجموعة البيانات (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [اختيار GPU فردي (العربية)](./GPU-TIER-SELECTION-GUIDE.ar.md) | [حلول OOM (العربية)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يحتاج المطورون الذين يختارون بين بطاقة GPU فردية بسعة **24 GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** وبطاقة **32 GB ([RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4))** إلى معرفة نماذج LLM مفتوحة الأوزان التي تعمل بالكامل على بطاقة واحدة عند سياق **8K** و**32K** دون تفريغ الطبقات إلى المعالج (CPU offloading).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بياناتنا لـ 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`) و**ملخص توافق فئات GPU** (`open_llm_vram_gpu_fit_summary.csv`، concurrency = 1) وفق المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. تغطية مجموعة البيانات (100 نموذج): بطاقة واحدة 24GB مقابل 32GB

| فئة GPU | INT4 (8K) | INT4 (32K) | FP8 / INT8 (8K) | FP8 / INT8 (32K) | FP16 / BF16 (8K) | FP16 / BF16 (32K) |
|---|---|---|---|---|---|---|
| **24 GB (RTX 4090)** | **76 / 100** | **61 / 100** | 54 / 100 | 49 / 100 | 38 / 100 | 35 / 100 |
| **32 GB (RTX 5090)** | **77 / 100** | **76 / 100** | 59 / 100 | 58 / 100 | 42 / 100 | 38 / 100 |

- **الخلاصة الأساسية:** الانتقال من 24 GB إلى 32 GB يتيح تشغيل **+15 نموذجًا إضافيًا عند 32K INT4** (`61 → 76`)، مما ينقل فئة **27B–32B** بالكامل من تشغيل محدود بسياق 8K إلى تشغيل كامل بسياق 32K على بطاقة واحدة.

---

## 2. أشهر النماذج المفتوحة على 24GB مقابل 32GB (بدقة INT4 / Q4)

| النموذج | سياق 8K (GB) | سياق 32K (GB) | هل يناسب 24GB (RTX 4090)؟ | هل يناسب 32GB (RTX 5090)؟ | صفحة VRAM للنموذج |
|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | نعم (8K و32K) | نعم (8K و32K) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | نعم (8K و32K) | نعم (8K و32K) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | نعم (8K و32K) | نعم (8K و32K) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | نعم (8K و32K) | نعم (8K و32K) | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 8K فقط | **نعم (8K و32K)** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-Coder-32B** | **20.22** | **26.22** | 8K فقط | **نعم (8K و32K)** | [qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 8K فقط | **نعم (8K و32K)** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 8K فقط | **نعم (8K و32K)** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. انشر أو تحقق من السياق والتزامن المخصصين

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **فئات بطاقات GPU الاستهلاكية ومحطات العمل:** [RTX 4090 (24GB)](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار وتُحدّث بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
