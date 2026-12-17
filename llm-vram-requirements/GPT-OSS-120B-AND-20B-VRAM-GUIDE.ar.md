# دليل VRAM لنماذج GPT-OSS-120B وGPT-OSS-20B: الدقة والسياق واختيار بطاقة GPU (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل MoE VRAM](./MOE-VRAM-GUIDE.ar.md) | [دليل بطاقة فردية 80GB A100 مقابل H100](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يعتمد كلٌّ من **GPT-OSS-120B (116.8B MoE)** و**GPT-OSS-20B (21.0B MoE)** على معمارية Grouped-Query Attention (GQA) بذاكرة *KV cache* مدمجة، مما يتيح الاستدلال بسياق طويل يصل إلى **128K** مع زيادة معتدلة في استهلاك ذاكرة KV.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** الخاصة بنا (`open_llm_vram_dataset.csv`، مستخدم فردي، `إجمالي VRAM = الأوزان + ذاكرة KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. متطلبات VRAM لنموذج GPT-OSS-120B (116.8B MoE)

| الدقة | السياق | الأوزان (GB) | ذاكرة KV Cache (GB) | حمل التشغيل (GB) | إجمالي VRAM (GB) | التوصية بتكوين GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 58.40 | 0.56 | 3.92 | **62.88** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4 (4-bit)** | 32K | 58.40 | 2.25 | 3.92 | **64.57** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4 (4-bit)** | 128K | 58.40 | 9.00 | 3.92 | **71.32** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **FP8 / INT8 (8-bit)** | 8K | 116.80 | 0.56 | 6.84 | **124.20** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8 (8-bit)** | 32K | 116.80 | 2.25 | 6.84 | **125.89** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8 (8-bit)** | 128K | 116.80 | 9.00 | 6.84 | **132.64** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP16 / BF16 (16-bit)** | 8K | 233.60 | 0.56 | 12.68 | **246.84** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16 (16-bit)** | 32K | 233.60 | 2.25 | 12.68 | **248.53** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16 (16-bit)** | 128K | 233.60 | 9.00 | 12.68 | **255.28** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |

- **صفحة VRAM المخصّصة:** [https://cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. متطلبات VRAM لنموذج GPT-OSS-20B (21.0B MoE)

| الدقة | السياق | الأوزان (GB) | ذاكرة KV Cache (GB) | حمل التشغيل (GB) | إجمالي VRAM (GB) | التوصية بتكوين GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 10.50 | 0.38 | 1.52 | **12.40** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4 (4-bit)** | 32K | 10.50 | 1.50 | 1.52 | **13.53** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4 (4-bit)** | 128K | 10.50 | 6.00 | 1.52 | **18.02** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 8K | 21.00 | 0.38 | 2.05 | **23.43** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 32K | 21.00 | 1.50 | 2.05 | **24.55** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP8 / INT8 (8-bit)** | 128K | 21.00 | 6.00 | 2.05 | **29.05** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP16 / BF16 (16-bit)** | 8K | 42.00 | 0.38 | 3.10 | **45.48** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16 (16-bit)** | 32K | 42.00 | 1.50 | 3.10 | **46.60** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16 (16-bit)** | 128K | 42.00 | 6.00 | 3.10 | **51.10** | `1× A100 80GB` / `4× RTX 3090` |

- **صفحة VRAM المخصّصة:** [https://cloudgpu.app/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. روابط النشر والحاسبة

- **استئجار RTX 3090 / RTX 4090 / RTX 5090:** [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار L40S / A100 / H100 / H200:** [L40S 48GB](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
