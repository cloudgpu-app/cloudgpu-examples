# دليل تخطيط ذاكرة VRAM لتعدد بطاقات GPU لنماذج LLM: توازي الموترات 2× / 4× / 8× (2026)

[← العودة إلى بطاقة البيانات بالعربية](./README.ar.md) | [English Version](./MULTI-GPU-GUIDE.md) | [حاسبة VRAM التفاعلية (العربية)](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). جميع الأرقام أدناه مأخوذة مباشرةً من مجموعة البيانات المفتوحة [`open_llm_vram_multi_gpu.csv`](./open_llm_vram_multi_gpu.csv) (`32K` سياق، `concurrency = 1`، ذاكرة FP16 KV Cache)، وبنفس معادلة [حاسبة VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- **أوزان النموذج (GB)** = `المعاملات (B) × البتات ÷ 8`
- **KV Cache (GB)** = معادلة معمارية GQA / MHA / MLA من ملف `config.json` الرسمي
- **حمل التشغيل (GB)** = `1.0 GB + 5% × الأوزان`
- **أقل عدد بطاقات** = أصغر تكوين من مضاعفات العدد 2 (`1`، `2`، `4`، `8`؛ ويُكتب `>8` إذا تجاوز عقدة 8 بطاقات)

---

## 1. مصفوفة تعدد بطاقات GPU لأشهر نماذج LLM مفتوحة الأوزان (سياق 32K، Concurrency = 1)

| النموذج | الدقة | إجمالي VRAM (GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | L40S (48 GB) | H100 (80 GB) | H200 (141 GB) | B200 (192 GB) | صفحة تفاصيل VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1412.24** | >8 | >8 | >8 | >8 | >8 | **8×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | **8×** | **4×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **355.42** | >8 | >8 | **8×** | **8×** | **4×** | **2×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | **8×** | **8×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | INT4 / Q4 | **229.38** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | INT4 / Q4 | **130.25** | **8×** | **8×** | **4×** | **2×** | **1×** | **1×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | FP16 / BF16 | **248.53** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | FP8 / INT8 | **125.89** | **8×** | **4×** | **4×** | **2×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | INT4 / Q4 | **64.57** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B** | FP16 / BF16 | **159.26** | **8×** | **8×** | **4×** | **2×** | **2×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | FP8 / INT8 | **85.13** | **4×** | **4×** | **2×** | **2×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **48.06** | **4×** | **2×** | **2×** | **1×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | FP16 / BF16 | **77.88** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **43.44** | **2×** | **2×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **26.22** | **2×** | **1×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

---

## 2. إجابات مباشرة لأسئلة تعدد بطاقات GPU

### كم بطاقة GPU مطلوبة لتشغيل DeepSeek-R1 (671B)؟
- **FP8 الأصلي (707.69 GB @ 32K):** يتطلب **8× H200 (1,128 GB)** أو **4× B200 (768 GB)**. عقدة 8× H100 (640 GB) لا تكفي لاستيعاب أوزان FP8 وKV Cache وحمل التشغيل معاً.
- **INT4 / Q4 (355.42 GB):** يعمل على **8× L40S (384 GB)** أو **8× H100 (640 GB)** أو **4× H200 (564 GB)** أو **2× B200 (384 GB)**.
- **FP16 / BF16 (1,412.24 GB):** يتطلب **8× B200 (1,536 GB)**.

### هل يمكن تشغيل Llama 3.3 70B على بطاقتي RTX 4090 (48 GB) أو RTX 5090 (64 GB)؟
- عند **سياق 32K** يحتاج **Llama 3.3 70B INT4** إلى **48.06 GB** (يتجاوز 48 GB بفارق طفيف)؛ خفض السياق إلى **8K** (40.56 GB) يتيح تشغيله باستقرار على **2× RTX 4090**.
- على **2× RTX 5090 (64 GB)** يتبقى نحو 15.94 GB هامشاً عند سياق 32K.

### كم بطاقة H100 أو H200 مطلوبة لنموذج Qwen3-235B-A22B؟
- **INT4 (130.25 GB):** **1× H200 (141 GB)** أو **1× B200 (192 GB)** أو **2× H100 (160 GB)**.
- **FP8 (253.62 GB):** **4× H100 (320 GB)** أو **2× H200 (282 GB)** أو **2× B200 (384 GB)**.
- **FP16 / BF16 (500.38 GB):** **8× H100 (640 GB)** أو **4× H200 (564 GB)** أو **4× B200 (768 GB)**.

---

## 3. الأسعار والتوفّر على CloudGPU

تعتمد CloudGPU **الفوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع الأسعار الحالية في [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) والتوفّر الفعلي في [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4).

*بصيانة **فريق CloudGPU** (`https://cloudgpu.app`).*
