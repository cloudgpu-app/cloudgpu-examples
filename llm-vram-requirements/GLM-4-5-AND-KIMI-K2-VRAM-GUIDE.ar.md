# دليل VRAM لنماذج GLM-4.5 (355B MoE) وKimi K2 (1T MoE): الدقة والسياق وحجم العنقود (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل MoE VRAM](./MOE-VRAM-GUIDE.ar.md) | [دليل عنقود 8× H100 مقابل H200 مقابل B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يُعدّ **GLM-4.5 (355B MoE، GQA)** و**Kimi K2 (1T MoE، MLA)** نموذجين رائدين مفتوحي الأوزان من فئة Mixture-of-Experts بخصائص ذاكرة متميزة: يناسب **GLM-4.5** عنقود **8× RTX 5090 (256 GB)** بدقة INT4 حتى 128K (`233.38 GB`) وعنقود **8× A100/H100 (640 GB)** بدقة FP8 حتى 128K (`419.75 GB`)، بينما يستخدم **Kimi K2** آلية Multi-head Latent Attention (MLA) لتبقى ذاكرة *KV cache* عند **8.58 GB فقط عند 128K**، مما يتيح تشغيله على **8× A100/H100 (640 GB)** بدقة INT4 (`534.58 GB`) وعلى **8× H200 (1,128 GB)** بدقة FP8 (`1,059.58 GB`).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** الخاصة بنا (`open_llm_vram_dataset.csv`، مستخدم فردي، `إجمالي VRAM = الأوزان + ذاكرة KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. متطلبات VRAM لنموذج GLM-4.5 (355B MoE)

| الدقة | السياق | الأوزان (GB) | ذاكرة KV Cache (GB) | حمل التشغيل (GB) | إجمالي VRAM (GB) | التوصية بتكوين GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 177.50 | 2.88 | 9.88 | **190.25** | `1× B200 192GB` / `8× RTX 3090` / `4× A100 80GB` |
| **INT4 / Q4 (4-bit)** | 32K | 177.50 | 11.50 | 9.88 | **198.88** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 177.50 | 46.00 | 9.88 | **233.38** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 355.00 | 2.88 | 18.75 | **376.62** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 32K | 355.00 | 11.50 | 18.75 | **385.25** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 128K | 355.00 | 46.00 | 18.75 | **419.75** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP16 / BF16 (16-bit)** | 8K | 710.00 | 2.88 | 36.50 | **749.38** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 710.00 | 11.50 | 36.50 | **758.00** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 710.00 | 46.00 | 36.50 | **792.50** | `8× H200 141GB` / `8× B200 192GB` |

- **صفحة VRAM المخصّصة:** [https://cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. متطلبات VRAM لنموذج Kimi K2 (1T MoE، MLA)

| الدقة | السياق | الأوزان (GB) | ذاكرة KV Cache (GB) | حمل التشغيل (GB) | إجمالي VRAM (GB) | التوصية بتكوين GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 500.00 | 0.54 | 26.00 | **526.54** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 500.00 | 2.14 | 26.00 | **528.14** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 500.00 | 8.58 | 26.00 | **534.58** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 1,000.00 | 0.54 | 51.00 | **1,051.54** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 1,000.00 | 2.14 | 51.00 | **1,053.14** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 1,000.00 | 8.58 | 51.00 | **1,059.58** | `8× H200 141GB` / `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 2,000.00 | 0.54 | 101.00 | **2,101.54** | متعدد العقد (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 32K | 2,000.00 | 2.14 | 101.00 | **2,103.14** | متعدد العقد (`2× 8× H200` / `2× 8× B200`) |
| **FP16 / BF16 (16-bit)** | 128K | 2,000.00 | 8.58 | 101.00 | **2,109.58** | متعدد العقد (`2× 8× H200` / `2× 8× B200`) |

- **صفحة VRAM المخصّصة:** [https://cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. روابط النشر والحاسبة

- **استئجار عناقيد A100 / H100 / H200 / B200:** [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار Multi-GPU RTX 4090 48GB / RTX 5090:** [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
