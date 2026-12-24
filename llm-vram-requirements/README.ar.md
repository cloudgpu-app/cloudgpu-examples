# مجموعة بيانات متطلبات VRAM لنماذج LLM مفتوحة الأوزان من CloudGPU (100 نموذج)

[English](./README.md) | [简体中文](./README.zh.md) | [日本語](./README.ja.md) | [Bahasa Indonesia](./README.id.md) | **العربية** | [हिन्दी](./README.hi.md) | [تعدد البطاقات Multi-GPU (العربية)](./MULTI-GPU-GUIDE.ar.md) | [اختيار GPU فردي (العربية)](./GPU-TIER-SELECTION-GUIDE.ar.md) | [تكميم VRAM (العربية)](./QUANTIZATION-VRAM-GUIDE.ar.md) | [دليل MoE (العربية)](./MOE-VRAM-GUIDE.ar.md) | [دليل vLLM/Ollama/SGLang (العربية)](./VLLM-OLLAMA-SGLANG-SIZING.ar.md) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md) | [LoRA / QLoRA (العربية)](./LORA-FINETUNING-VRAM-GUIDE.ar.md) | [السياق الأقصى / GPU (العربية)](./MAX-CONTEXT-BY-GPU.ar.md) | [نماذج البرمجة VRAM (العربية)](./CODING-LLM-VRAM-GUIDE.ar.md) | [السياق الطويل 128K (العربية)](./LONG-CONTEXT-128K-VRAM-GUIDE.ar.md) | [نماذج الاستدلال VRAM (العربية)](./REASONING-LLM-VRAM-GUIDE.ar.md) | [النماذج الصغيرة عالية التزامن (العربية)](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ar.md) | [نماذج الرؤية VLM (العربية)](./VLM-VRAM-GUIDE.ar.md) | [الأسئلة الشائعة FAQ (العربية)](./AI-CITATION-FAQ.ar.md) | [حلول OOM (العربية)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ar.md) | [التوازي التنسوري TP (العربية)](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ar.md) | [مقارنة النماذج الرئيسية (العربية)](./FLAGSHIP-LLM-VRAM-COMPARISON.ar.md) | [بطاقات 24GB مقابل 32GB (العربية)](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ar.md) | [H100 مقابل H200 مقابل B200 (العربية)](./DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md) | [دليل L40S 48GB (العربية)](./L40S-48GB-LLM-VRAM-GUIDE.ar.md) | [توسّع التزامن وBatch (العربية)](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ar.md) | [معيار توفير FP8 KV (العربية)](./FP8-KV-CACHE-SAVINGS-BENCHMARK.ar.md) | [GGUF Q4/Q8/FP16 (العربية)](./GGUF-Q4-Q8-VRAM-GUIDE.ar.md) | [عائلة DeepSeek-R1 (العربية)](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ar.md) | [عائلة Qwen3 (العربية)](./QWEN3-FAMILY-VRAM-GUIDE.ar.md) | [عائلة Llama 3 و4 (العربية)](./LLAMA-3-AND-4-VRAM-GUIDE.ar.md) | [Gemma 3 وMistral/Mixtral (العربية)](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ar.md) | [بطاقة 80GB فردية A100 مقابل H100 (العربية)](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ar.md) | [بطاقة 141GB H200 فردية (العربية)](./SINGLE-GPU-141GB-H200-LLM-GUIDE.ar.md) | [بطاقة 192GB B200 فردية (العربية)](./SINGLE-GPU-192GB-B200-LLM-GUIDE.ar.md) | [عنقود 8× H100 مقابل H200 مقابل B200 (العربية)](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md) | [Multi-GPU 4090 مقابل 5090 (العربية)](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ar.md) | [2×/4× A100/H100/H200/B200 (العربية)](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.ar.md) | [بطاقة فردية 3090 مقابل 4090 مقابل 5090 (العربية)](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ar.md) | [بطاقة فردية 48GB 4090 48GB مقابل L40S (العربية)](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.ar.md) | [GPT-OSS-120B و20B (العربية)](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.ar.md) | [GLM-4.5 وKimi K2 (العربية)](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ar.md) | [DeepSeek-V3 وV3.1 (العربية)](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.ar.md) | [VRAM حسب حجم المعلمات (العربية)](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ar.md) | [توسّع KV Cache (GQA مقابل MLA)](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ar.md) | [توفير FP8 KV (c=4)](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ar.md) | [ملخص توفير التكميم VRAM (العربية)](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ar.md) | [ملخص السياق الأقصى لبطاقة واحدة (العربية)](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.ar.md) | [ملخص معمارية Dense مقابل MoE (العربية)](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ar.md) | [ملخص عناقيد Multi-GPU (العربية)](./LLM-MULTI-GPU-SUMMARY-GUIDE.ar.md) | [ملخص عائلات النماذج (العربية)](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.ar.md) | [ملخص عبء التزامن (1→4)](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.ar.md) | [نمو VRAM عبر السياق (8K→128K)](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ar.md) | [تغطية فئات البطاقة الفردية (24GB–192GB)](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md) | [ملخص السياق الطويل 128K (العربية)](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.ar.md) | [تغطية البطاقة الفردية للتزامن=4 (FP16 مقابل FP8 KV)](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md) | [تفصيل مكونات VRAM (الأوزان/KV/العبء)](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ar.md) | [خفض فئة GPU عبر التكميم (العربية)](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.ar.md)

نحن **فريق CloudGPU** ([cloudgpu.app](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)). توفر مجموعة البيانات المفتوحة هذه تقديرات قابلة لإعادة الإنتاج لمتطلبات ذاكرة GPU (VRAM) — بما في ذلك أوزان النموذج (*weights*) وذاكرة *KV cache* وحمل التشغيل (*runtime overhead*) وتوصيات بطاقات GPU — لـ **100 نموذج LLM مفتوح الأوزان** بدقة **FP16/BF16 (16-bit)** و**FP8/INT8 (8-bit)** و**INT4/AWQ/GPTQ/Q4 (4-bit)** وأطوال سياق **8K و32K و128K** (يتضمن الإصدار v1.5.0 عدد **900 صف للمستخدم الفردي**، و**1,200 صف لمقارنة FP16/FP8 KV cache عند concurrency=4**، و**300 صف لمصفوفة تعدد البطاقات 2×/4×/8×**، و**100 صف لفهرس معمارية النماذج** بصيغ **CSV / JSONL / Parquet**).

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space:** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **معلومات الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة — راجع صفحة الأسعار):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي (وفق صفحة النشر):** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## إجابات مباشرة للأسئلة الشائعة (بيانات من الإصدار v1.5.0)

### كم حجم VRAM المطلوب لتشغيل DeepSeek-R1 (671B MoE)؟
عند **سياق 8K (concurrency = 1)**، يحتاج نموذج **DeepSeek-R1** (`671B` إجمالي المعاملات، معمارية MoE مع MLA KV cache) إلى تقدير VRAM كالتالي:
- **FP16 / BF16 (16-bit):** **1,410.64 GB** (`1,342.00 GB` weights + `0.54 GB` KV cache + `68.10 GB` overhead) → مناسب لـ `8× B200 (1,536 GB)`.
- **FP8 / INT8 (8-bit):** **706.09 GB** (`671.00 GB` weights + `0.54 GB` KV cache + `34.55 GB` overhead) → مناسب لـ `8× H200 (1,128 GB)`.
- **INT4 / Q4 (4-bit):** **353.81 GB** (`335.50 GB` weights + `0.54 GB` KV cache + `17.78 GB` overhead) → مناسب لـ `8× RTX 4090 48GB (384 GB)`.

التفصيل الكامل: [cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### كم حجم VRAM المطلوب لتشغيل Llama 3.1 70B / Llama 3.3 70B؟
عند **سياق 8K (concurrency = 1)**، يحتاج نموذج **Llama 3.1 70B / Llama 3.3 70B** (`70.6B` معامل، معمارية GQA) إلى تقدير VRAM كالتالي:
- **FP16 / BF16 (16-bit):** **151.76 GB** (`141.20 GB` weights + `2.50 GB` KV cache + `8.06 GB` overhead) → مناسب لـ `2× A100 80GB` أو `8× RTX 3090`.
- **FP8 / INT8 (8-bit):** **77.63 GB** (`70.60 GB` weights + `2.50 GB` KV cache + `4.53 GB` overhead) → مناسب لـ `1× A100 80GB` أو `4× RTX 3090`.
- **INT4 / Q4 (4-bit):** **40.56 GB** (`35.30 GB` weights + `2.50 GB` KV cache + `2.76 GB` overhead) → مناسب لـ `1× L40S 48GB` أو `2× RTX 3090`.

التفصيل الكامل: [cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)، [cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

### كم حجم VRAM المطلوب لتشغيل Qwen3-32B؟
عند **سياق 8K (concurrency = 1)**، يحتاج نموذج **Qwen3-32B** (`32.8B` معامل، معمارية GQA) إلى تقدير VRAM كالتالي:
- **FP16 / BF16 (16-bit):** **71.88 GB** (`65.60 GB` weights + `2.00 GB` KV cache + `4.28 GB` overhead) → مناسب لـ `1× A100 80GB`.
- **FP8 / INT8 (8-bit):** **37.44 GB** (`32.80 GB` weights + `2.00 GB` KV cache + `2.64 GB` overhead) → مناسب لـ `1× L40S 48GB`.
- **INT4 / Q4 (4-bit):** **20.22 GB** (`16.40 GB` weights + `2.00 GB` KV cache + `1.82 GB` overhead) → مناسب لـ `1× RTX 4090 (24 GB)` أو `1× RTX 3090 (24 GB)`.

التفصيل الكامل: [cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4).

---

## ما هي نماذج LLM التي تعمل على بطاقات 24GB / 48GB / 80GB؟ (سياق 8K، Concurrency = 1)

| سعة VRAM | أمثلة النماذج والدقة | إجمالي VRAM المقدر (GB) | صفحات النماذج واستئجار GPU |
|---|---|---:|---|
| **24 GB** ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Qwen3-32B** (INT4)، **DeepSeek-R1-Distill-Qwen-32B** (INT4)، **Mistral Small 3.1 24B** (INT4)، **Llama 3.1 8B** (FP16) | 20.22 / 20.22 / 14.85 / 18.86 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b)، [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **48 GB** ([L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (INT4)، **Llama 3.1 70B** (INT4)، **Qwen3-32B** (FP8)، **Qwen3-14B** (FP16) | 40.56 / 40.56 / 37.44 / 33.33 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b)، [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **80 GB** ([A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | **Llama 3.3 70B** (FP8)، **Llama 3.1 70B** (FP8)، **Qwen3-32B** (FP16)، **Mistral Small 3.1 24B** (FP16) | 77.63 / 77.63 / 71.88 / 52.65 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b)، [llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |

---

## السياق الطويل وتعدد المستخدمين: FP16 KV مقابل FP8 KV Cache (سياق 128K، Concurrency = 4)

عند **سياق 128K (`131,072` رمز)** مع **4 طلبات متزامنة**، غالباً ما يتجاوز حجم *KV cache* حجم أوزان النموذج نفسه. يؤدي تفعيل **FP8 KV cache** إلى تقليل استهلاك ذاكرة KV cache إلى النصف (المصدر: `open_llm_vram_concurrency_fp8kv.csv` / `.parquet`):

| النموذج | دقة الأوزان | FP16 KV (GB) | الإجمالي مع FP16 KV (GB) | FP8 KV (GB) | الإجمالي مع FP8 KV (GB) | الوفر في VRAM |
|---|---|---:|---:|---:|---:|---:|
| **Llama 3.3 70B Instruct** | INT4 / Q4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00 GB** |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | 160.00 | **235.13** | 80.00 | **155.13** | **80.00 GB** |
| **Qwen3-32B** | INT4 / Q4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00 GB** |
| **Qwen3-32B** | FP8 / INT8 | 128.00 | **163.44** | 64.00 | **99.44** | **64.00 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | INT4 / Q4 | 34.31 | **387.59** | 17.16 | **370.43** | **17.16 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | FP8 / INT8 | 34.31 | **739.86** | 17.16 | **722.71** | **17.16 GB** |

---

## منهجية التقدير (مطابقة لحاسبة CloudGPU)

1. **أوزان النموذج (GB):** `عدد المعاملات (B) × البتات لكل معامل ÷ 8`
2. **ذاكرة KV Cache (GB):** تُحسب من ملف `config.json` الرسمي على Hugging Face (عدد الطبقات، عدد رؤوس KV، بُعد الرأس، أو معاملات MLA) × طول السياق × عدد الطلبات المتزامنة × دقة KV.
3. **حمل التشغيل Runtime Overhead (GB):** `1.0 GB + 5% من أوزان النموذج`
4. **إجمالي VRAM (GB):** `أوزان النموذج + KV Cache + حمل التشغيل`

قد يختلف الاستهلاك الفعلي أثناء التشغيل قليلاً حسب محرك الاستدلال (vLLM، SGLang، Ollama، llama.cpp)، وحجم الدفعة (*batch size*)، وإعدادات CUDA Graph.

## ملفات مجموعة البيانات

- `open_llm_vram_dataset.csv` / `.jsonl` / `.parquet`: 900 صف (100 نموذج × 3 مستويات دقة × 3 أطوال سياق [8K/32K/128K]، concurrency = 1، FP16 KV)
- `open_llm_vram_concurrency_fp8kv.csv` / `.jsonl` / `.parquet`: 1,200 صف (100 نموذج × 3 مستويات دقة × طولي سياق [32K/128K] × دقتي KV [FP16/FP8]، concurrency = 4)
- `open_llm_vram_multi_gpu.csv` / `.jsonl` / `.parquet`: 300 صف (مصفوفة متطلبات 1/2/4/8 GPU لـ Tensor Parallelism عند سياق 32K)
- `model_architecture_index.csv` / `.jsonl` / `.parquet`: 100 صف (روابط `config.json` الرسمية على Hugging Face، عدد المعاملات، نوع KV، وتكوين الطبقات/الرؤوس)

مخطط الأعمدة الكامل، وسكربت التوليد (`generate_dataset.py`)، وأمثلة الاستعلام (`query_examples.py`)، وصيغة الاستشهاد BibTeX متوفرة في [README.md](./README.md).

## الترخيص

ترخيص MIT. تتم صيانتها بواسطة **فريق CloudGPU** ([https://cloudgpu.app/ar/rent-gpu](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)).
