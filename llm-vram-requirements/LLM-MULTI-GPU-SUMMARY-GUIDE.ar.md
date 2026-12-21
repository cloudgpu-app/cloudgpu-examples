# دليل ملخص تغطية VRAM لعناقيد Multi-GPU (2× / 4× / 8× عبر 100 نموذج LLM مفتوح الأوزان، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تعدد البطاقات Multi-GPU (العربية)](./MULTI-GPU-GUIDE.ar.md) | [عنقود 8× H100 مقابل H200 مقابل B200 (العربية)](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). كم عدد نماذج LLM مفتوحة الأوزان الإضافية التي يمكنك تشغيلها عند التوسّع من بطاقة واحدة إلى **2× أو 4× أو 8× بطاقات GPU**؟ انطلاقًا من **مجموعة بيانات 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدولًا مشتقًا من 54 صفًا ([`open_llm_vram_multi_gpu_summary.csv`](./open_llm_vram_multi_gpu_summary.csv) / [`.jsonl`](./open_llm_vram_multi_gpu_summary.jsonl)) يقيس بدقة تغطية النماذج، وعدد النماذج الجديدة المفتوحة مقارنة ببطاقة واحدة، ووسيط الهامش المتبقي من VRAM عند **سياق 32K** (`إجمالي VRAM = الأوزان + KV Cache + 1.0 GB + 5% × الأوزان`، مستخدم واحد، FP16 KV cache).

---

## 1. ملخص تغطية Multi-GPU بدقة INT4 / Q4 (سياق 32K، 100 نموذج)

| نوع البطاقة | العنقود | إجمالي VRAM (GB) | يلائم 1× GPU | يلائم العنقود | إضافي مقارنة بـ 1× | وسيط الهامش (GB) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 4090 (24 GB)** | **2×** | 48 | 61 | **77** | +16 | 35.60 |
| **RTX 4090 (24 GB)** | **4×** | 96 | 61 | **90** | +29 | 81.24 |
| **RTX 4090 (24 GB)** | **8×** | 192 | 61 | **91** | +30 | 177.23 |
| **RTX 5090 (32 GB)** | **2×** | 64 | 76 | **86** | +10 | 49.35 |
| **RTX 5090 (32 GB)** | **4×** | 128 | 76 | **90** | +14 | 113.24 |
| **RTX 5090 (32 GB)** | **8×** | 256 | 76 | **94** | +18 | 241.04 |
| **L40S / RTX 4090 48GB** | **2×** | 96 | 77 | **90** | +13 | 81.24 |
| **L40S / RTX 4090 48GB** | **4×** | 192 | 77 | **91** | +14 | 177.23 |
| **L40S / RTX 4090 48GB** | **8×** | 384 | 77 | **99** | +22 | 367.67 |
| **A100 / H100 (80 GB)** | **2×** | 160 | 89 | **91** | +2 | 145.23 |
| **A100 / H100 (80 GB)** | **4×** | 320 | 89 | **95** | +6 | 305.03 |
| **A100 / H100 (80 GB)** | **8×** | 640 | 89 | **100** | +11 | 623.11 |
| **H200 (141 GB)** | **2×** | 282 | 91 | **95** | +4 | 267.03 |
| **H200 (141 GB)** | **4×** | 564 | 91 | **100** | +9 | 547.11 |
| **H200 (141 GB)** | **8×** | 1,128 | 91 | **100** | +9 | 1,111.11 |
| **B200 (192 GB)** | **2×** | 384 | 91 | **99** | +8 | 367.67 |
| **B200 (192 GB)** | **4×** | 768 | 91 | **100** | +9 | 751.11 |
| **B200 (192 GB)** | **8×** | 1,536 | 91 | **100** | +9 | 1,519.11 |

---

## 2. مقارنة عناقيد 8× لمركز البيانات عبر الدقات (سياق 32K)

| عنقود 8× | إجمالي VRAM (GB) | يلائم FP16 / BF16 | يلائم FP8 / INT8 | يلائم INT4 / Q4 |
|---|---:|---:|---:|---:|
| **8× A100 / H100 (80 GB)** | 640 | 91 / 100 | 95 / 100 | **100 / 100** |
| **8× H200 (141 GB)** | 1,128 | 95 / 100 | **100 / 100** | **100 / 100** |
| **8× B200 (192 GB)** | 1,536 | **99 / 100** | **100 / 100** | **100 / 100** |

---

## 3. إجابات مباشرة لأسئلة اختيار عناقيد Multi-GPU

### ما أصغر عنقود Multi-GPU يستوعب جميع النماذج الـ 100 عند سياق 32K؟
**الإجابة المباشرة:** بدقة **INT4 / Q4**، يستوعب **4× H200 (564 GB)** أو **8× A100 / H100 (640 GB)** أو **4× B200 (768 GB)** **جميع النماذج الـ 100 / 100** (بما في ذلك Kimi K2 بحجم 1T). وبدقة **FP8 / INT8**، يستوعب **8× H200 (1,128 GB)** أو **8× B200 (1,536 GB)** **جميع النماذج الـ 100 / 100**. ودون استخدام بطاقات 80GB+، يغطي **8× L40S / RTX 4090 48GB (384 GB)** عدد **99 / 100 نموذج** بدقة INT4.

### كم نموذجًا إضافيًا يفتح عند الترقية من 1× إلى 4× RTX 4090 أو RTX 5090؟
**الإجابة المباشرة:** الترقية من `1×` إلى **4× RTX 4090 (96 GB)** تفتح **+29 نموذجًا إضافيًا** عند 32K بدقة INT4 (**61 → 90 نموذجًا**، بما يغطي فئة 70B كاملة مع هامش واسع لـ KV cache). كما يغطي **4× RTX 5090 (128 GB)** عدد **90 / 100 نموذج**، ويصل **8× RTX 5090 (256 GB)** إلى **94 / 100 نموذج**.

---

## 4. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **صفحات استئجار GPU:** [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
