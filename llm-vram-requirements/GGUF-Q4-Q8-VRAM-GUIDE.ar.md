# دليل متطلبات VRAM لصيغ GGUF Q4 وQ8 وFP16 في Ollama وllama.cpp (2026)

[← العودة إلى README العربي](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل تكميم VRAM](./QUANTIZATION-VRAM-GUIDE.ar.md) | [دليل vLLM / Ollama / SGLang](./VLLM-OLLAMA-SGLANG-SIZING.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). في **Ollama** و**llama.cpp**، يخفض **Q4** (صيغة GGUF 4-bit مثل `Q4_K_M`) ذاكرة أوزان النموذج بنحو 75% مقارنة بـ FP16، بينما يخفض **Q8** (صيغة GGUF 8-bit مثل `Q8_0`) ذاكرة الأوزان بنحو 50% مع الحفاظ على دقة قريبة جداً من FP16. جميع الأرقام أدناه مأخوذة مباشرة من **مجموعة البيانات المفتوحة لـ 100 نموذج** (`open_llm_vram_dataset.csv`، للمستخدم الفردي، `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`).

---

## 1. مقارنة متطلبات VRAM بين Q4 وQ8 وFP16 (سياق 8K و32K)

| النموذج | Q4 (4-bit) 8K (GB) | Q4 (4-bit) 32K (GB) | Q8 (8-bit) 8K (GB) | Q8 (8-bit) 32K (GB) | FP16 8K (GB) | البطاقة الموصى بها 1× GPU (Q4 / Q8) | صفحة VRAM المخصصة |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24GB (Q4 8K) / 32GB (Q4 32K) / 48GB (Q8) | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 48GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)، Q4 8K) / 80GB ([H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)، Q8 8K) | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. ملاحظات عملية لتحديد الذاكرة في Ollama وllama.cpp

- **راقب إعداد `num_ctx` في Ollama:** رفع السياق من 8K إلى 32K يضيف **+11.62 GB** في **Gemma 3 27B** (`19.26 → 30.88 GB` بدقة Q4) و**+6.00 GB** في **Qwen3-32B** (`20.22 → 26.22 GB` بدقة Q4)، مما ينقل النموذجين من فئة 24GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) إلى 32GB ([RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
- **فعّل تكميم KV cache عند الاقتراب من الحد:** ضبط `OLLAMA_KV_CACHE_TYPE=q8_0` (أو `-ctk q8_0 -ctv q8_0` في `llama-server`) يخفض ذاكرة KV cache إلى النصف، مما يُبقي **Llama 3.3 70B Q4 32K** بأريحية تحت حد **48 GB ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4))**.

---

## 3. افحص أي نموذج وانشر مباشرة

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار هذه الوثيقة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
