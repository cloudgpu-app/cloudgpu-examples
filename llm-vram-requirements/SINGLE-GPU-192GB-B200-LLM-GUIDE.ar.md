# دليل نماذج LLM على بطاقة 192GB B200 فردية: سعة السياق الطويل لـ FP16 70B وFP8 123B–141B (2026)

[← العودة إلى README مجموعة البيانات (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية لبطاقات GPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل بطاقة 141GB H200 الفردية](./SINGLE-GPU-141GB-H200-LLM-GUIDE.ar.md) | [دليل H100 مقابل H200 مقابل B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). توفّر بطاقة **NVIDIA B200 192GB** الفردية **192 GB من ذاكرة HBM3e VRAM**، مما يتيح نشرًا على **1× GPU** لكلٍّ من **نماذج 70B–72B بدقة FP16/BF16 كاملة عند سياق 32K**، و**Mistral Large 123B وMixtral 8x22B (141B MoE) بدقة FP8 عند سياق 128K**، و**Qwen3-235B-A22B بدقة INT4 عند سياق 128K** من دون الحاجة إلى التوازي التنسوري متعدد البطاقات.

جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة بيانات 100 نموذج مفتوح الأوزان** الخاصة بنا (`open_llm_vram_dataset.csv`، لمستخدم واحد، `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. كم نموذجًا من أصل 100 نموذج LLM مفتوح الأوزان يتّسع على 1× 192GB B200؟

| الدقة | سياق 8K (≤ 192 GB) | سياق 32K (≤ 192 GB) | سياق 128K (≤ 192 GB) | الفرق مقارنةً بـ 1× 141GB H200 (32K) |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ (4-bit)** | **92 / 100** | **91 / 100** | **91 / 100** | +0 نموذج (+1 عند 8K/128K) |
| **FP8 / INT8 (8-bit)** | **90 / 100** | **90 / 100** | **90 / 100** | +2 نموذج |
| **FP16 / BF16 (16-bit)** | **85 / 100** | **85 / 100** | **82 / 100** | +8 نماذج |

---

## 2. نماذج ممثّلة من فئة 70B–235B متاحة على 1× 192GB B200

| النموذج | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 8K (GB) | FP16 32K (GB) | ملخص الملاءمة على 1× 192GB B200 | صفحة VRAM المخصّصة |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **78.06** | **85.13** | **115.13** | **151.76** | **159.26** | يتّسع بدقة FP16 كاملة حتى 32K وFP8 128K على 1× B200 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **79.17** | **87.34** | **117.34** | **156.17** | **163.67** | يتّسع بدقة FP16 كاملة حتى 32K وFP8 128K على 1× B200 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **82.22** | **121.45** | **139.45** | 231.40 | 235.90 | يتّسع بدقة FP8 128K مع هامش متاح ~52 GB على 1× B200 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **109.58** | **141.15** | **174.15** | 262.05 | 270.30 | يتّسع بدقة FP8 حتى 128K على 1× B200 | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **103.03** | **156.05** | **177.05** | 298.85 | 304.10 | يتّسع بدقة FP8 حتى 128K على 1× B200 | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **147.88** | 253.62 | 271.25 | 495.97 | 500.38 | يتّسع بدقة INT4 حتى 128K على 1× B200 (وFP8 على 2× B200) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. روابط النشر والحاسبة

- **استئجار B200 192GB:** [https://cloudgpu.app/ar/rent-b200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **حاسبة VRAM التفاعلية لبطاقات GPU (6 لغات):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم الصيانة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
