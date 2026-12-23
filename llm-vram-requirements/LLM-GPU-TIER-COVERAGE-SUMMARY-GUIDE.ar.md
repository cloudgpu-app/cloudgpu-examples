# ملخص تغطية فئات VRAM للبطاقة الفردية: من 24 GB إلى 192 GB (100 نموذج LLM مفتوح الأوزان، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [نمو VRAM عبر السياق (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ar.md) | [English Version](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم عدد نماذج LLM مفتوحة الأوزان التي تلائم بطاقة GPU فردية سعة **24 GB أو 32 GB أو 48 GB أو 80 GB أو 141 GB أو 192 GB**، وما أكبر حجم معلمات يمكن لكل فئة تشغيله؟ من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدول ملخص تغطية مشتق من 9 صفوف ([`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_gpu_tier_coverage_summary.jsonl)) عبر أطوال السياق **8K و32K و128K** × دقة **FP16 وFP8 وINT4** (`concurrency=1`، FP16 KV cache، `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. تغطية النماذج عبر 6 فئات VRAM للبطاقة الفردية (100 نموذج، تزامن = 1)

| السياق | الدقة | 24 GB ([4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 38 (حتى 10.3B) | 42 (حتى 14.0B) | 54 (حتى 21.0B) | 75 (حتى 34.8B) | 77 (حتى 46.7B) | 85 (حتى 78.0B) |
| **8K** | **FP8** | 54 (حتى 21.0B) | 59 (حتى 24.0B) | 76 (حتى 41.9B) | 83 (حتى 72.7B) | 89 (حتى 123.0B) | 90 (حتى 141.0B) |
| **8K** | **INT4** | **76** (حتى 41.9B) | **77** (حتى 46.7B) | **85** (حتى 78.0B) | **90** (حتى 141.0B) | **91** (حتى 235.0B) | **92** (حتى 355.0B) |
| **32K** | **FP16** | 35 (حتى 9.4B) | 38 (حتى 12.2B) | 52 (حتى 21.0B) | 73 (حتى 33.7B) | 77 (حتى 46.7B) | 85 (حتى 78.0B) |
| **32K** | **FP8** | 49 (حتى 15.9B) | 58 (حتى 24.0B) | 75 (حتى 34.8B) | 77 (حتى 46.7B) | 88 (حتى 116.8B) | 90 (حتى 141.0B) |
| **32K** | **INT4** | **61** (حتى 32.0B) | **76** (حتى 46.7B) | **77** (حتى 46.7B) | **89** (حتى 123.0B) | **91** (حتى 235.0B) | **91** (حتى 235.0B) |
| **128K** | **FP16** | 17 (حتى 8.0B) | 26 (حتى 9.4B) | 40 (حتى 15.9B) | 60 (حتى 32.0B) | 77 (حتى 46.7B) | 82 (حتى 70.6B) |
| **128K** | **FP8** | 27 (حتى 15.7B) | 39 (حتى 21.0B) | 56 (حتى 32.0B) | 75 (حتى 46.7B) | 88 (حتى 116.8B) | 90 (حتى 141.0B) |
| **128K** | **INT4** | **36** (حتى 21.0B) | **45** (حتى 32.0B) | **61** (حتى 46.7B) | **85** (حتى 116.8B) | **90** (حتى 141.0B) | **91** (حتى 235.0B) |

---

## 2. إجابات مباشرة لأسئلة اختيار البطاقة الفردية

### كم عدد نماذج LLM مفتوحة الأوزان التي تلائم بطاقة 24 GB مقابل 32 GB مقابل 48 GB؟
**إجابة مباشرة:** عند **سياق 32K بدقة INT4** (`concurrency=1`)، تلائم **بطاقة 24 GB** ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عدد **61 / 100** نموذجًا (حتى `32.0B`)، وترفع **بطاقة 32 GB** ([RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) التغطية إلى **76 / 100** نموذجًا (حتى `46.7B`)، بينما تغطي **بطاقة 48 GB** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عدد **77 / 100** عند 32K و**85 / 100** عند 8K (حتى `78.0B` بما يشمل نماذج فئة 70B بدقة INT4).

### متى تحتاج إلى بطاقة مراكز بيانات بسعة 80 GB أو 141 GB أو 192 GB؟
**إجابة مباشرة:** تغطي **بطاقة 80 GB فردية** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عدد **90 / 100** نموذجًا عند 8K INT4 و**85 / 100** حتى عند **128K INT4** (حتى `116.8B`). ويتيح الانتقال إلى **141 GB** ([H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) أو **192 GB** ([B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) تشغيل نماذج MoE بحجم `235B`–`355B` بدقة INT4 ونماذج `70B+` بدقة **FP16** على بطاقة واحدة (حتى `78.0B` عند 8K/32K و`70.6B` عند 128K على B200).

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار GPU لاستدلال LLM وvLLM:** [استدلال LLM](https://cloudgpu.app/ar/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [استضافة vLLM](https://cloudgpu.app/ar/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
