# الحد الأقصى لطول السياق والتزامن حسب فئة GPU (v2.2.3)

[العودة إلى README (العربية)](./README.ar.md) | [English](./MAX-CONTEXT-BY-GPU.md) | [简体中文](./MAX-CONTEXT-BY-GPU.zh-CN.md) | [日本語](./MAX-CONTEXT-BY-GPU.ja.md) | [Bahasa Indonesia](./MAX-CONTEXT-BY-GPU.id.md) | [دليل Multi-GPU (العربية)](./MULTI-GPU-GUIDE.ar.md) | [KV Cache / FP8 KV (العربية)](./KV-CACHE-VRAM-GUIDE.ar.md)

تتم صيانته بواسطة **فريق CloudGPU** (`https://cloudgpu.app`). جميع الأرقام أدناه مأخوذة مباشرة من [`open_llm_vram_max_context_by_gpu.csv`](./open_llm_vram_max_context_by_gpu.csv) (متوفر أيضاً بصيغ `.jsonl` و`.parquet`)، ومحسوبة بنفس المعادلة المفتوحة المستخدمة في [حاسبة VRAM لبطاقات GPU من CloudGPU](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) (`../hf-vram-calculator-space/vram_calc.py`):

- **الذاكرة الأساسية (Base VRAM)** = `weights_gb + overhead_gb`، حيث `weights_gb = params_b × bits / 8` و`overhead_gb = 1.0 + 0.05 × weights_gb`.
- **الميزانية المتبقية لـ KV** = `gpu_vram_gb − base_vram_gb`.
- **إجمالي رموز KV القصوى** (طول السياق × عدد الطلبات المتزامنة) = `floor((remaining_gb × 1024³) / kv_bytes_per_token)`.

---

## الحد الأقصى لرموز السياق على GPU واحد (FP16 KV Cache مقابل FP8 KV Cache)

> توضح القيم **إجمالي ميزانية رموز ذاكرة KV cache** (السياق × التزامن) التي تتسع على GPU واحد بعد أوزان النموذج وهامش وقت التشغيل. تعني القيمة `0` أن أوزان النموذج + الهامش وحدها تتجاوز سعة VRAM لتلك البطاقة.

| النموذج | الدقة | Base VRAM (GB) | 24 GB (RTX 4090) FP16 KV | 32 GB (RTX 5090) FP16 KV | 48 GB (L40S) FP16 KV / FP8 KV | 80 GB (H100 / A100) FP16 KV / FP8 KV | 141 GB (H200) FP16 KV | 192 GB (B200) FP16 KV | صفحة VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Llama 3.3 70B Instruct | INT4 (4-bit) | 38.06 | 0 | 0 | 32,571 / 65,142 | 137,428 / 274,857 | 337,313 | 504,430 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.3 70B Instruct | FP8/INT8 (8-bit) | 75.13 | 0 | 0 | 0 / 0 | 15,958 / 31,916 | 215,842 | 382,959 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | INT4 (4-bit) | 18.22 | 23,674 | 56,442 | 121,978 / 243,957 | 253,050 / 506,101 | 502,906 | 711,802 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP8/INT8 (8-bit) | 35.44 | 0 | 0 | 51,445 / 102,891 | 182,517 / 365,035 | 432,373 | 641,269 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Qwen3-32B | FP16/BF16 (16-bit) | 69.88 | 0 | 0 | 0 / 0 | 41,451 / 82,903 | 291,307 | 500,203 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Gemma 3 27B IT | INT4 (4-bit) | 15.39 | 18,202 | 35,114 | 68,939 / 137,879 | 136,589 / 273,179 | 265,547 | 373,364 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Mistral Small 3.1 24B | INT4 (4-bit) | 13.60 | 68,157 | 120,586 | 225,443 / 450,887 | 435,159 / 870,318 | 834,928 | 1,169,162 | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| Llama 3.1 8B Instruct | FP16/BF16 (16-bit) | 17.86 | 50,298 | 115,834 | 246,906 / 493,813 | 509,050 / 1,018,101 | 1,008,762 | 1,426,554 | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | INT4 (4-bit) | 62.32 | 0 | 0 | 0 / 0 | 257,483 / 514,967 | 1,145,860 | 1,888,601 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| gpt-oss-120b (MoE) | FP8/INT8 (8-bit) | 123.64 | 0 | 0 | 0 / 0 | 0 / 0 | 252,823 | 995,564 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## إجابات مباشرة على الأسئلة الشائعة حول السياق الطويل والتزامن

### 1. ما هو الحد الأقصى لطول السياق لنموذج Llama 3.3 70B على بطاقة L40S 48 GB مقابل H100 80 GB؟
- **على بطاقة [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) 48 GB واحدة (INT4):** تبلغ الذاكرة الأساسية **38.06 GB** (`35.30 GB` أوزان + `2.76 GB` هامش)، مما يترك `9.94 GB` لذاكرة KV cache. عند `327,680` بايت/رمز (FP16 KV)، يبلغ الحد الأقصى **32,571 رمزاً** (أقل بقليل من طلب واحد بطول 32,768 رمزاً). تفعيل **FP8 KV cache** يضاعف السعة إلى **65,142 رمزاً** (طلبان متزامنان بطول 32K).
- **على بطاقة [H100](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) أو [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) واحدة (INT4):** يتبقى `41.94 GB` من VRAM، مما يدعم حتى **137,428 رمزاً** مع FP16 KV (سياق 128K كامل لمستخدم واحد) أو **274,857 رمزاً** مع FP8 KV (حتى 8 طلبات متزامنة بطول 32K).
- **بأوزان FP8/INT8:** تصل الذاكرة الأساسية إلى **75.13 GB**، لذا تترك بطاقة 80 GB واحدة **15,958 رمزاً** فقط لـ FP16 KV (أو **31,916 رمزاً** مع FP8 KV). لتشغيل Llama 3.3 70B بدقة 8-bit وسياق طويل، انتقل إلى بطاقة [H200](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) 141 GB واحدة (**215,842 رمزاً** FP16 KV) أو بطاقتين 80 GB.

### 2. هل يمكن تشغيل Qwen3-32B (INT4) بسياق 32K على بطاقة RTX 4090 24 GB؟
- **ليس مع FP16 KV cache:** يستهلك Qwen3-32B INT4 ذاكرة أساسية قدرها **18.22 GB**، مما يترك `5.78 GB` على بطاقة [RTX 4090](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 24 GB. عند `262,144` بايت/رمز (FP16 KV)، يقف الحد الأقصى عند **23,674 رمزاً**.
- **طريقتان لتشغيل سياق 32K+:** فعّل **FP8 KV cache** على بطاقة 24 GB (بحد أقصى **47,349 رمزاً**)، أو انتقل إلى [RTX 5090](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 32 GB (**56,442 رمزاً** FP16 KV) أو [L40S](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) 48 GB (**121,978 رمزاً** FP16 KV).

### 3. كم عدد الطلبات المتزامنة بطول 32K التي يخدمها gpt-oss-120b (INT4) على 1× H100 80 GB مقابل 1× H200 141 GB؟
- نظراً لاستخدام `gpt-oss-120b` ذاكرة KV cache مدمجة (`73,728` بايت/رمز لـ FP16 KV) وذاكرة أساسية `62.32 GB` عند INT4:
  - **1× H100 80 GB:** **257,483 رمزاً** مع FP16 KV (~7 طلبات متزامنة بطول 32K) أو **514,967 رمزاً** مع FP8 KV (~15 طلباً متزامناً بطول 32K).
  - **1× H200 141 GB:** **1,145,860 رمزاً** مع FP16 KV (~34 طلباً متزامناً بطول 32K).
  - **1× [B200](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) 192 GB:** **1,888,601 رمزاً** مع FP16 KV (~57 طلباً متزامناً بطول 32K).

---

## الحاسبة التفاعلية، الأسعار وتوفر GPU

- **حاسبة VRAM التفاعلية:** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **تأجير GPU على CloudGPU:** [https://cloudgpu.app/ar/rent-gpu](https://cloudgpu.app/ar/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، حد أدنى دقيقة واحدة، تتوقف الفوترة فور حذف المثيل):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفر GPU المباشر:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)
