# دليل استكشاف أخطاء نفاد الذاكرة CUDA Out-of-Memory (OOM) وإصلاحها لتشغيل وضبط نماذج LLM (2026)

[← العودة إلى README مجموعة البيانات (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل KV Cache وFP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md) | [دليل أحجام vLLM / Ollama / SGLang (العربية)](./VLLM-OLLAMA-SGLANG-SIZING.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). تحدث معظم أخطاء `torch.cuda.OutOfMemoryError` أو `No available memory for the cache blocks` في vLLM بسبب واحد من أربعة أسباب متوقعة: **طول السياق الافتراضي مرتفع جدًا**، أو **ذاكرة FP16 KV cache تحت التزامن**، أو **دقة الأوزان غير المناسبة**، أو **عدم تفعيل التوازي متعدد البطاقات (Tensor Parallelism)**.

جميع أرقام VRAM أدناه مأخوذة مباشرة من **مجموعة بياناتنا لـ 100 نموذج LLM مفتوح الأوزان** (`open_llm_vram_dataset.csv`) باستخدام المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. مصفوفة سريعة: عرض OOM → السبب الجذري → الحل

| الخطأ / العَرَض | السبب الأكثر شيوعًا | تعديل الإعدادات الفوري (Flag / Config) | متى تحتاج إلى الترقية لفئة GPU أعلى |
|---|---|---|---|
| `CUDA out of memory` فور تحميل النموذج | أوزان النموذج + حمل التشغيل تتجاوز VRAM البطاقة الواحدة (مثلًا: Llama 3.3 70B FP8 = **75.13 GB** أساسي على بطاقة 48 GB) | انتقل من FP16 إلى FP8/INT8 أو INT4/AWQ/GPTQ (`--quantization awq_marlin` / `fp8`) | إذا بقيت أوزان INT4 + حمل التشغيل أكبر من VRAM بطاقة واحدة (مثلًا: DeepSeek-R1 INT4 = **353.81 GB** → 8× 48GB / 8× 80GB) |
| vLLM `ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache` | الإعداد الافتراضي `--max-model-len` يحاول حجز KV cache لسياق 128K على بطاقة 24 GB–48 GB | قيّد `--max-model-len 16384` أو `32768`، وفعّل `--kv-cache-dtype fp8` | إذا كان عبء العمل يتطلب فعلًا سياق 128K كاملًا (مثلًا: Gemma 3 27B INT4 128K = **77.39 GB** → [A100/H100 80 GB](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
| يحدث OOM فقط عند إرسال 3–4 مستخدمين للطلبات في وقت واحد | تتضاعف ذاكرة KV cache المتزامنة خطيًا مع حجم الدفعة (مثلًا: Qwen3-14B INT4 عند 32K وconcurrency=4 = **28.77 GB** مع FP16 KV) | فعّل `--kv-cache-dtype fp8` (يخفض Qwen3-14B إلى **18.77 GB**)، وخفّض `--max-num-seqs`، أو اضبط `--gpu-memory-utilization 0.90` | عندما يتجاوز FP8 KV + التزامن المستهدف سعة البطاقة → انتقل من 24 GB إلى [L40S 48 GB](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) أو [H100 80 GB](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| OOM أثناء الضبط الدقيق QLoRA / LoRA | قيمة `micro_batch_size` كبيرة أو `seq_len` طويل أو تعطيل *gradient checkpointing* | فعّل `gradient_checkpointing=True`، واضبط `per_device_train_batch_size=1` و`optim="paged_adamw_8bit"` وFlashAttention-2 | يتطلب QLoRA لنماذج 70B–72B نحو ~46–56 GB → [A100/H100 80 GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)؛ ويتطلب BF16 LoRA لنماذج 70B إعداد Multi-GPU |

---

## 2. إعدادات المحركات الدقيقة لإيقاف OOM دون تغيير العتاد

### vLLM
```bash
vllm serve <model_id> \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4
```
- **سبب النجاح:** يخفض `--kv-cache-dtype fp8` ذاكرة KV cache بنسبة **50%** (مثلًا: ينخفض Llama 3.3 70B عند 128K من **78.06 GB** إلى **58.06 GB**؛ وينخفض Qwen3-14B عند 32K وconcurrency=4 من **28.77 GB** إلى **18.77 GB**).

### SGLang
```bash
python3 -m sglang.launch_server \
  --model-path <model_id> \
  --context-length 32768 \
  --kv-cache-dtype fp8_e5m2 \
  --mem-fraction-static 0.88
```

### Ollama
```bash
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_NUM_PARALLEL=2 \
ollama serve
```
- **سبب النجاح:** يخفض `OLLAMA_FLASH_ATTENTION=1` مع `OLLAMA_KV_CACHE_TYPE=q8_0` ذاكرة KV cache إلى النصف مقارنةً بـ FP16، مما يمنع نقل الطبقات الصامت إلى المعالج (CPU offloading) على بطاقات 24 GB ([RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)).

---

## 3. تحقق من هامش VRAM الدقيق قبل النشر

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **فئات استئجار بطاقات GPU:** [RTX 4090 (24GB)](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار وتُحدّث بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
