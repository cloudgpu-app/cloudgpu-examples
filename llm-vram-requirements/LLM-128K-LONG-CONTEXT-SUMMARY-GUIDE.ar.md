# ملخص ذاكرة VRAM لنماذج LLM مفتوحة الأوزان بسياق طويل 128K (100 نموذج، 2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [توسّع KV Cache (GQA مقابل MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ar.md) | [English Version](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). كم حجم ذاكرة GPU (VRAM) التي تحتاجها نماذج LLM مفتوحة الأوزان عند **سياق طويل 128K (`131,072` رمزًا، تزامن = 1، FP16 KV cache)**، وما النسبة التي يستهلكها KV cache من هذه الذاكرة؟ من **مجموعة بيانات 100 نموذج مفتوح الأوزان** (`open_llm_vram_dataset.csv`)، أنشأنا جدول ملخص مشتق من 15 صفًا لسياق 128K ([`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) / [`.jsonl`](./open_llm_vram_128k_long_context_summary.jsonl)) عبر **جميع النماذج المئة** و4 فئات لحجم المعلمات (`<=8B`، `9B-35B`، `36B-100B`، `>100B`) × **FP16 وFP8 وINT4** (`Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. إجمالي VRAM ونسبة KV Cache عند سياق 128K (INT4 / Q4، تزامن = 1)

| فئة المعلمات | النماذج | وسيط إجمالي VRAM (GB) | وسيط KV Cache (GB) | وسيط نسبة KV (%) | يلائم 24 GB | يلائم 48 GB | يلائم 80 GB | يلائم 141 GB (H200) | يلائم 192 GB (B200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **جميع النماذج المئة** | 100 | **33.60** | 20.00 | **63.5%** | **36** | **61** | **85** | **90** | **91** |
| **≤ 8B** | 28 | **15.34** | 13.50 | **75.7%** | **25** | **26** | **28** | **28** | **28** |
| **9B – 35B** | 47 | **33.60** | 24.00 | **64.1%** | **11** | **33** | **46** | **47** | **47** |
| **36B – 100B** | 10 | **78.06** | 40.00 | **50.9%** | 0 | **2** | **9** | **10** | **10** |
| **> 100B** | 15 | **235.00** | 23.50 | **12.6%** | 0 | 0 | **2** | **5** | **6** |

---

## 2. مقارنة الدقة عبر جميع النماذج المئة عند سياق 128K

| الدقة | أدنى VRAM (GB) | وسيط VRAM (GB) | أقصى VRAM (GB) | وسيط نسبة KV (%) | يلائم 24 GB | يلائم 48 GB | يلائم 80 GB | يلائم 141 GB | يلائم 192 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 3.53 | **64.56** | 2109.58 | 31.4% | 17 | 40 | 60 | 77 | 82 |
| **FP8 / INT8 (8-bit)** | 3.01 | **45.02** | 1059.58 | 47.4% | 27 | 56 | 75 | 88 | 90 |
| **INT4 / AWQ / GPTQ / Q4** | 2.76 | **33.60** | 534.58 | 63.5% | **36** | **61** | **85** | **90** | **91** |

---

## 3. إجابات مباشرة لأسئلة VRAM عند السياق الطويل 128K

### لماذا يهيمن KV cache على VRAM عند سياق 128K؟
**إجابة مباشرة:** عند سياق 128K مع FP16 KV cache، يستحوذ KV cache وحده على وسيط **63.5%** من إجمالي VRAM عبر جميع النماذج المئة في INT4 (و**75.7%** لنماذج `≤8B`، و**64.1%** لنماذج `9B–35B`، و**50.9%** لنماذج `36B–100B`). يؤدي تكميم الأوزان من FP16 إلى INT4 إلى تقليص ذاكرة الأوزان بمقدار 4×، لكنه يترك FP16 KV cache دون تغيير—لذلك غالبًا ما يلزم تفعيل **FP8 KV cache** لتشغيل أعباء 128K على البطاقات الأصغر.

### أي بطاقة GPU فردية تغطي غالبية النماذج المئة عند سياق 128K؟
**إجابة مباشرة:** في INT4 عند سياق 128K (تزامن=1)، تلائم **بطاقة 48 GB فردية** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ar/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عدد **61 / 100 نموذجًا**، وتلائم **بطاقة 80 GB فردية** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) عدد **85 / 100 نموذجًا** (بما في ذلك `9 / 10` نماذج من فئة `36B–100B`)، بينما تلائم **بطاقة 141 GB [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** عدد **90 / 100 نموذجًا** (`100%` من جميع النماذج `≤100B`).

---

## 4. موارد CloudGPU ذات الصلة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
