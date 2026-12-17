# دليل VRAM لنماذج DeepSeek-V3 وDeepSeek-V3.1 (671B MoE) + V2-Lite: معمارية MLA وحجم العنقود (2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل عائلة DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ar.md) | [دليل عنقود 8× H100 مقابل H200 مقابل B200](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). يشترك **DeepSeek-V3** و**DeepSeek-V3.1** (`671B` إجمالي المعلمات MoE) في معمارية Multi-head Latent Attention (MLA)، مما يُبقي ذاكرة *KV cache* للمستخدم الفردي عند **0.54 GB فقط عند 8K** و**8.58 GB عند 128K**. ونتيجةً لذلك، يعمل كلا النموذجين على **8× RTX 4090 48GB (384 GB)** بدقة INT4 (`353.81–361.85 GB`)، وعلى **8× H200 (1,128 GB)** بدقة FP8 الأصلية (`706.09–714.13 GB`)، وعلى **8× B200 (1,536 GB)** بدقة FP16/BF16 (`1,410.64–1,418.68 GB`).

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** الخاصة بنا (`open_llm_vram_dataset.csv`، مستخدم فردي، `إجمالي VRAM = الأوزان + ذاكرة KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. متطلبات VRAM لنموذجي DeepSeek-V3 وDeepSeek-V3.1 (671B MoE، MLA)

| الدقة | السياق | الأوزان (GB) | ذاكرة KV Cache (GB) | حمل التشغيل (GB) | إجمالي VRAM (GB) | التوصية بتكوين GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K | 335.50 | 0.54 | 17.78 | **353.81** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 32K | 335.50 | 2.14 | 17.78 | **355.42** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4 (4-bit)** | 128K | 335.50 | 8.58 | 17.78 | **361.85** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8 (8-bit)** | 8K | 671.00 | 0.54 | 34.55 | **706.09** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 32K | 671.00 | 2.14 | 34.55 | **707.69** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8 (8-bit)** | 128K | 671.00 | 8.58 | 34.55 | **714.13** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 8K | 1,342.00 | 0.54 | 68.10 | **1,410.64** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 32K | 1,342.00 | 2.14 | 68.10 | **1,412.24** | `8× B200 192GB` |
| **FP16 / BF16 (16-bit)** | 128K | 1,342.00 | 8.58 | 68.10 | **1,418.68** | `8× B200 192GB` |

- **صفحات VRAM المخصّصة:** [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [deepseek-v3-1](https://cloudgpu.app/vram/deepseek-v3-1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. متطلبات VRAM على بطاقة فردية لنموذج DeepSeek-V2-Lite (15.7B MoE، MLA)

| الدقة | السياق | الأوزان (GB) | ذاكرة KV Cache (GB) | حمل التشغيل (GB) | إجمالي VRAM (GB) | التوصية بتكوين GPU |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4 (4-bit)** | 8K / 32K / 128K | 7.85 | 0.24 / 0.95 / 3.80 | 1.39 | **9.48 / 10.19 / 13.04** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8 (8-bit)** | 8K / 32K / 128K | 15.70 | 0.24 / 0.95 / 3.80 | 1.79 | **17.72 / 18.43 / 21.28** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP16 / BF16 (16-bit)** | 8K / 32K / 128K | 31.40 | 0.24 / 0.95 / 3.80 | 2.57 | **34.21 / 34.92 / 37.77** | `1× L40S 48GB` / `1× RTX 4090 48GB` |

- **صفحة VRAM المخصّصة:** [deepseek-v2-lite](https://cloudgpu.app/vram/deepseek-v2-lite?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. روابط النشر والحاسبة

- **استئجار عناقيد H200 / B200 / A100:** [H200 141GB](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **استئجار RTX 4090 48GB / L40S / RTX 3090:** [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
