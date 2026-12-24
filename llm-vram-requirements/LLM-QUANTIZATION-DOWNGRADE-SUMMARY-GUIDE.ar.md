# ملخص خفض فئة GPU عبر التكميم: كم نموذجًا ينتقل إلى بطاقة 24 GB / 48 GB / 80 GB؟ (100 نموذج، 2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تفصيل مكونات VRAM](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ar.md) | [تغطية فئات البطاقة الفردية](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم توفر عملية تكميم نموذج LLM مفتوح الأوزان من **FP16 → FP8** أو **FP8 → INT4** أو **FP16 → INT4** من ذاكرة GPU (VRAM)، وكم عدد النماذج التي تصبح قابلة للتشغيل حديثًا على بطاقة واحدة بسعة **24 GB أو 48 GB أو 80 GB**؟ من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدول ملخص خفض فئة التكميم المشتق من 9 صفوف ([`open_llm_vram_quantization_downgrade_summary.csv`](./open_llm_vram_quantization_downgrade_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_downgrade_summary.jsonl)) عبر سياقات **8K و32K و128K** (`concurrency=1`، ذاكرة FP16 KV cache، المعادلة: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. توفير VRAM عبر التكميم والنماذج المضافة لفئات البطاقة الفردية (100 نموذج، التزامن = 1)

| السياق | انتقال الدقة | وسيط VRAM الموفّرة (GB) | وسيط خفض إجمالي VRAM (%) | يناسب حديثًا 24 GB ([4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | يناسب حديثًا 48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | يناسب حديثًا 80 GB ([A100](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|
| **8K** | **FP16 → FP8** | 16.49 | 46.8% | +16 | +22 | +8 |
| **8K** | **FP8 → INT4** | 8.24 | 44.1% | +22 | +9 | +7 |
| **8K** | **FP16 → INT4** | **24.73** | **70.3%** | **+38** | **+31** | **+15** |
| **32K** | **FP16 → FP8** | 16.49 | 43.4% | +14 | +23 | +4 |
| **32K** | **FP8 → INT4** | 8.24 | 38.2% | +12 | +2 | +12 |
| **32K** | **FP16 → INT4** | **24.73** | **65.0%** | **+26** | **+25** | **+16** |
| **128K** | **FP16 → FP8** | 16.49 | 33.7% | +10 | +16 | +15 |
| **128K** | **FP8 → INT4** | 8.24 | 25.4% | +9 | +5 | +10 |
| **128K** | **FP16 → INT4** | **24.73** | **50.6%** | **+19** | **+21** | **+25** |

---

## 2. إجابات مباشرة لأسئلة خفض فئة GPU عبر التكميم

### كم عدد النماذج التي تنتقل إلى بطاقة فردية بسعة 24 GB أو 48 GB عبر تكميم FP16 → INT4؟
**إجابة مباشرة:** عند **سياق 8K** (`concurrency=1`)، يوفر التكميم من **FP16 إلى INT4** وسيطًا قدره **24.73 GB (`-70.3%`)**، مما يتيح تشغيل **+38 نموذجًا** حديثًا على بطاقة فردية بسعة **24 GB** ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) و**+31 نموذجًا** على بطاقة فردية بسعة **48 GB** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)). وحتى عند **سياق 32K**، يفتح تكميم FP16 → INT4 عدد **+26 نموذجًا** لفئة 24 GB و**+25 نموذجًا** لفئة 48 GB.

### لماذا تنخفض نسبة خفض إجمالي VRAM من FP16 → INT4 من 70.3% عند 8K إلى 50.6% عند 128K؟
**إجابة مباشرة:** يوفر تكميم الأوزان نفس الوسيط المطلق البالغ **24.73 GB** عند كل طول سياق (بما في ذلك 5% من حمل التشغيل المتناسب مع الأوزان)، لكن **FP16 KV cache** لا يتقلص عند تكميم الأوزان. وعند سياق 128K، تشغل ذاكرة KV cache حصة أكبر بكثير من إجمالي VRAM، مما يخفض نسبة التوفير الإجمالية من **70.3%** (8K) إلى **65.0%** (32K) و**50.6%** (128K) — ومع ذلك، يظل يضيف **+25 نموذجًا** حديثًا إلى بطاقة فردية بسعة **80 GB** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

---

## 3. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار GPU لاستدلال LLM وvLLM:** [استدلال LLM](https://cloudgpu.app/ar/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [استضافة vLLM](https://cloudgpu.app/ar/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم الصيانة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
