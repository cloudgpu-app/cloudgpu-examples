# مرجع ذاكرة VRAM لنماذج LLM مفتوحة الأوزان حسب حجم المعلمات (≤4B إلى 1T MoE، 2026)

[← العودة إلى README مجموعة البيانات](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [ملف CSV لملخص فئات المعلمات](./open_llm_vram_param_tier_summary.csv) | [دليل اختيار بطاقة GPU فردية](./GPU-TIER-SELECTION-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم سعة VRAM التي يحتاجها فعلياً نموذج LLM مفتوح الأوزان بحجم **7B** أو **32B** أو **70B** أو **120B** أو **671B**؟ يقدّم الجدول أدناه ملخصاً مباشراً مقسّماً إلى **6 فئات معلمات** تغطي جميع **النماذج الـ 100** في مجموعة بياناتنا (`open_llm_vram_param_tier_summary.csv`، مستخدم فردي، `إجمالي VRAM = الأوزان + ذاكرة KV Cache + 1.0 GB + 5% × الأوزان`).

---

## 1. الوسيط والنطاق لذاكرة VRAM حسب فئة المعلمات (سياق 8K، مستخدم فردي)

| فئة المعلمات | عدد النماذج | INT4 / Q4 (GB) | FP8 / INT8 (GB) | FP16 / BF16 (GB) | فئة GPU النموذجية (INT4 → FP8) |
|---|---:|---:|---:|---:|---|
| **≤ 4B (طرفي / صغير)** | 17 | **2.95** (1.35–6.00) | **4.29** (1.61–7.99) | **6.94** (2.12–11.98) | `1× RTX 3090 (24GB)` |
| **7B–14B (صغير شائع)** | 32 | **6.40** (5.43–14.44) | **10.93** (9.42–21.63) | **19.85** (17.23–36.02) | `1× RTX 3090 / 4090 (24GB)` |
| **15B–35B (متوسط)** | 26 | **18.22** (9.48–21.14) | **33.77** (17.72–39.41) | **65.80** (34.21–75.95) | `1× RTX 4090 (24GB)` → `1× L40S 48GB` |
| **40B–80B (كثيف رئيسي)** | 10 | **40.56** (24.00–44.45) | **77.63** (45.99–85.40) | **151.76** (89.99–167.30) | `1× L40S 48GB` → `1× A100/H100 80GB` |
| **90B–250B (كبير / MoE)** | 6 | **65.61** (58.09–125.84) | **128.55** (113.74–249.22) | **254.44** (225.04–495.97) | `1× A100/H100 80GB` → `1× H200 141GB` |
| **300B–1T (MoE رائد)** | 9 | **353.81** (190.25–526.54) | **706.09** (376.62–1,051.54) | **1,410.64** (749.38–2,101.54) | `8× RTX 4090 48GB` → `8× H200 141GB` |

---

## 2. الوسيط والنطاق لذاكرة VRAM عند سياق 32K (مستخدم فردي)

| فئة المعلمات | INT4 / Q4 32K (GB) | FP8 / INT8 32K (GB) | FP16 / BF16 32K (GB) | الخلاصة الرئيسية عند 32K |
|---|---:|---:|---:|---|
| **≤ 4B** | **4.83** (1.63–15.00) | **6.29** (1.89–16.99) | **8.81** (2.40–20.98) | يعمل بسهولة على 1× GPU 24GB حتى بدقة FP16 |
| **7B–14B** | **9.51** (6.20–33.19) | **13.77** (10.40–40.39) | **22.60** (18.71–54.77) | 1× 24GB لـ INT4/FP8؛ 32GB/48GB لـ FP16 |
| **15B–35B** | **22.35** (10.19–30.88) | **38.78** (18.43–45.27) | **69.87** (34.92–81.58) | 1× RTX 5090 (32GB) لـ INT4؛ 1× 48GB لـ FP8 |
| **40B–80B** | **48.06** (27.00–51.95) | **85.13** (48.99–92.90) | **159.26** (92.99–174.80) | يتجاوز 70B INT4 حاجز 48GB عند 32K ← استخدم 1× 80GB |
| **90B–250B** | **70.57** (62.40–130.25) | **133.52** (118.05–253.62) | **259.42** (229.35–500.38) | 1× 80GB لـ INT4؛ 1× H200 141GB لـ FP8 |
| **300B–1T** | **355.42** (198.88–528.14) | **707.69** (385.25–1,053.14) | **1,412.24** (758.00–2,103.14) | تُبقي MLA زيادة KV عند 32K أقل من 2 GB لنماذج 671B–1T |

---

## 3. روابط النشر والحاسبة

- **استئجار بطاقات GPU فردية ومتعددة:** [RTX 3090](https://cloudgpu.app/ar/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة VRAM التفاعلية (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
