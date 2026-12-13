# دليل تقدير VRAM واستكشاف أخطاء OOM لمحركات vLLM وOllama وSGLang

[← العودة إلى README (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [تعدد البطاقات Multi-GPU](./MULTI-GPU-GUIDE.ar.md) | [اختيار GPU فردي](./GPU-TIER-SELECTION-GUIDE.ar.md)

نحن **فريق CloudGPU** ([https://cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). جميع أرقام VRAM المرجعية أدناه مستخرجة مباشرةً من **مجموعة بيانات متطلبات VRAM لنماذج LLM مفتوحة الأوزان من CloudGPU** (`open_llm_vram_dataset.csv` و`open_llm_vram_concurrency_fp8kv.csv`) باستخدام نفس المعادلة المعتمدة في [حاسبة GPU VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- **أوزان النموذج (GB)** = `params_b × bits_per_param ÷ 8`
- **ذاكرة KV Cache (GB)** = صيغة GQA / MHA / MLA الخاصة بكل معمارية من ملف `config.json` الرسمي على Hugging Face
- **حمل التشغيل Runtime Overhead (GB)** = `1.0 GB + 5% × الأوزان`

---

## كيف يختلف تخصيص VRAM بين vLLM وSGLang وOllama؟

حتى مع نفس النموذج وطول السياق بالضبط، تحجز محركات الاستدلال ذاكرة GPU بطرق مختلفة عند بدء التشغيل:

| محرك الاستدلال | سلوك تخصيص VRAM الافتراضي | أهم خيارات التحكم في الذاكرة | ممارسة الأمان الموصى بها |
|---|---|---|---|
| **vLLM** | يحجز مسبقًا نسبة ثابتة من إجمالي VRAM لمجمع PagedAttention KV cache (الافتراضي `0.90`). | `--gpu-memory-utilization`، `--max-model-len`، `--max-num-seqs`، `--kv-cache-dtype fp8`، `--enforce-eager` | خفّض `--gpu-memory-utilization` إلى `0.85` عند مشاركة البطاقة أو حدوث CUDA graph OOM، وحدّد `--max-model-len` وفق حمل العمل الفعلي. |
| **SGLang** | يحجز نسبة ثابتة من VRAM الحرة لذاكرة RadixAttention KV cache (الافتراضي `~0.88–0.90` حسب البطاقة). | `--mem-fraction-static`، `--context-length`، `--kv-cache-dtype fp8_e5m2`، `--disable-cuda-graph` | خفّض `--mem-fraction-static` إلى `0.80–0.85` عند تفعيل السياق الطويل أو التزامن المرتفع. |
| **Ollama (llama.cpp)** | يخصص الأوزان وKV cache ديناميكيًا حسب `num_ctx` (غالبًا `2048` أو `4096` افتراضيًا) و`OLLAMA_NUM_PARALLEL`. | `OLLAMA_MAX_LOADED_MODELS`، `OLLAMA_NUM_PARALLEL`، `OLLAMA_FLASH_ATTENTION=1`، `OLLAMA_KV_CACHE_TYPE=q8_0` | انتبه للتفريغ الصامت إلى المعالج (CPU offloading) عند رفع `num_ctx` إلى `32K` أو `128K` على بطاقات 24 GB / 48 GB. |

---

## ميزانيات VRAM المرجعية حسب النموذج وطول السياق والتزامن

### 1. خط الأساس لمستخدم واحد (`concurrency = 1`، ذاكرة FP16 KV Cache)

| النموذج | الدقة | إجمالي 8K (GB) | إجمالي 32K (GB) | إجمالي 128K (GB) | صفحة VRAM المخصصة |
|---|---|---:|---:|---:|---|
| **Llama 3.1 8B** | FP16 / BF16 | **18.86** | **21.86** | **33.86** | [cloudgpu.app/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B** | INT4 / Q4 | **6.22** | **9.22** | **21.22** | [cloudgpu.app/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-14B** | FP8 / INT8 | **17.79** | **21.54** | **36.54** | [cloudgpu.app/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-14B** | INT4 / Q4 | **10.02** | **13.77** | **28.77** | [cloudgpu.app/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-32B** | FP16 / BF16 | **71.88** | **77.88** | **101.88** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **67.44** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **20.22** | **26.22** | **50.22** | [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | FP8 / INT8 | **77.63** | **85.13** | **115.13** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | **48.06** | **78.06** | [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **706.09** | **707.69** | **714.13** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **353.81** | **355.42** | **361.85** | [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |

### 2. تزامن متعدد المستخدمين (`concurrency = 4`): مقارنة FP16 KV Cache مع FP8 KV Cache

عند خدمة 4 طلبات متزامنة في vLLM أو SGLang، تصبح ذاكرة KV cache العامل الأكبر عند سياق 32K–128K. يؤدي تحويل KV cache من FP16 إلى FP8 إلى خفض استهلاك KV cache إلى النصف:

| النموذج (أوزان INT4 / Q4) | السياق | التزامن | FP16 KV Cache (GB) | الإجمالي مع FP16 KV (GB) | FP8 KV Cache (GB) | الإجمالي مع FP8 KV (GB) | VRAM الموفّرة (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32K | 4 | 32.00 | **50.22** | 16.00 | **34.22** | **16.00** |
| **Qwen3-32B** | 128K | 4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00** |
| **Llama 3.3 70B** | 32K | 4 | 40.00 | **78.06** | 20.00 | **58.06** | **20.00** |
| **Llama 3.3 70B** | 128K | 4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00** |

---

## إجابات مباشرة: سيناريوهات OOM الشائعة وحلولها

### لماذا يحدث خطأ OOM في vLLM على بطاقة 24 GB مع Qwen3-32B INT4؟
- عند سياق **8K**، يحتاج **Qwen3-32B INT4** إلى **20.22 GB** (`16.40 GB` أوزان + `2.00 GB` KV cache + `1.82 GB` حمل تشغيل)، وهو مناسب لبطاقة 24 GB (مثل RTX 4090).
- لكن إذا قرأ vLLM قيمة `max_position_embeddings` الأصلية (32K+) دون تحديد `--max-model-len 8192`، يقفز خط الأساس عند 32K إلى **26.22 GB** ويتجاوز 24 GB قبل وصول أول طلب.
- **الحل:** مرّر `--max-model-len 8192 --gpu-memory-utilization 0.88` على بطاقات 24 GB، أو انتقل إلى بطاقة 32 GB (RTX 5090) أو 48 GB (L40S) لسياق 32K.

### لماذا يعمل Llama 3.3 70B INT4 على بطاقة L40S (48 GB) واحدة عند 8K ويفشل عند 32K؟
- عند سياق **8K (`concurrency = 1`)**، يحتاج **Llama 3.3 70B INT4** إلى **40.56 GB** (`35.30 GB` أوزان + `2.50 GB` KV cache + `2.76 GB` حمل تشغيل)، مما يترك ~7.44 GB هامشًا على بطاقة 48 GB.
- عند سياق **32K**، يتضاعف KV cache أربع مرات إلى `10.00 GB`، فيرتفع الإجمالي إلى **48.06 GB** متجاوزًا سعة 48 GB بقليل.
- **الحل:** حدّد `--max-model-len 16384`، أو فعّل FP8 KV cache (`--kv-cache-dtype fp8` في vLLM / `OLLAMA_KV_CACHE_TYPE=q8_0` في Ollama)، أو استخدم بطاقة **80 GB** (A100 80GB / H100) أو **2× RTX 5090 (64 GB)**.

### لماذا يتباطأ Ollama فجأة عند رفع `num_ctx` إلى 32K أو 128K؟
- على عكس vLLM (الذي يتوقف فورًا بخطأ CUDA OOM)، يقوم Ollama بتفريغ بعض الطبقات بصمت إلى ذاكرة النظام/المعالج (CPU) عندما يتجاوز إجمالي VRAM سعة البطاقة.
- على سبيل المثال، يستهلك **Qwen3-14B INT4** نحو **13.77 GB** عند 32K (مناسب لبطاقة 24 GB)، لكنه يرتفع إلى **28.77 GB** عند 128K فيفيض عن 24 GB وينتقل جزئيًا إلى CPU.
- **الحل:** فعّل Flash Attention وتكميم KV cache (`OLLAMA_FLASH_ATTENTION=1`، `OLLAMA_KV_CACHE_TYPE=q8_0`)، أو تحقّق من ميزانية السياق الدقيقة عبر [حاسبة GPU VRAM من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## نشر vLLM أو Ollama على CloudGPU

توفّر CloudGPU **فوترة بالدقيقة (بحد أدنى دقيقة واحدة، وتتوقف الفوترة فور إنهاء النسخة)**. راجع التوفّر الفعلي للبطاقات على [/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) والأسعار الحالية على [/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4):

- [قالب vLLM](https://cloudgpu.app/templates/vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [قالب Ollama](https://cloudgpu.app/templates/ollama?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [استئجار GPU](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [حاسبة GPU VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تتم الصيانة بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
