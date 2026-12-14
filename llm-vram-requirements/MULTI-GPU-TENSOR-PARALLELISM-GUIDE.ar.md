# دليل تقسيم VRAM واختيار بطاقات التوازي متعدد البطاقات (TP=2 / TP=4 / TP=8) (2026)

[← العودة إلى README مجموعة البيانات (العربية)](./README.ar.md) | [حاسبة VRAM التفاعلية](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [دليل Multi-GPU (العربية)](./MULTI-GPU-GUIDE.ar.md) | [حلول OOM (العربية)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ar.md)

نحن **فريق CloudGPU** (`https://cloudgpu.app`). عندما تتجاوز أوزان النموذج + ذاكرة KV cache + حمل التشغيل سعة VRAM لبطاقة GPU واحدة، يقوم **التوازي التنسوري (Tensor Parallelism, TP)** بتقسيم أوزان النموذج وKV cache بالتساوي عبر `2×` أو `4×` أو `8×` بطاقات GPU بحيث تحمل كل بطاقة `1/TP` من الأوزان وKV cache بالإضافة إلى حمل التشغيل المحلي.

جميع الأرقام أدناه مأخوذة مباشرة من **مصفوفة تعدد البطاقات (300 صف)** لدينا (`open_llm_vram_multi_gpu.csv`، سياق 32K، concurrency = 1) وفق المعادلة القابلة لإعادة الإنتاج: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`.

---

## 1. النماذج الرئيسية: مصفوفة عدد البطاقات الدقيقة TP=2 / TP=4 / TP=8 (سياق 32K)

| النموذج | الدقة | إجمالي VRAM (GB) | RTX 4090 (24GB) | RTX 5090 (32GB) | L40S (48GB) | H100 (80GB) | H200 (141GB) | B200 (192GB) | صفحة VRAM للنموذج |
|---|---|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | FP16 / BF16 | **159.26** | 8× | 8× | 4× | 2× | 2× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | **85.13** | 4× | 4× | 2× | 2× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | INT4 / AWQ | **48.06** | 4× | 2× | 2× | 1× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | 8× | 4× | 4× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | 8× | 8× | 4× | 2× | 2× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | INT4 / AWQ | **130.25** | 8× | 8× | 4× | 2× | 1× | 1× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | 8× | 8× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | 8× | 4× | 4× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | INT4 / AWQ | **229.38** | >8 | 8× | 8× | 4× | 2× | 2× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1,412.24** | >8 | >8 | >8 | >8 | >8 | 8× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | 8× | 4× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | INT4 / AWQ | **355.42** | >8 | >8 | 8× | 8× | 4× | 2× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. قواعد عملية للتوازي التنسوري (TP)

1. **اختر دائمًا قوى العدد 2 (`2` أو `4` أو `8`)**: يجب أن يقبل عدد رؤوس الانتباه (ورؤوس GQA KV) القسمة بالتساوي على `tensor_parallel_size`. تستخدم معظم النماذج المفتوحة بحجم 70B–671B عدد 8 رؤوس KV، مما يجعل `TP=2` و`TP=4` و`TP=8` قواسم دقيقة.
2. **احتسب هامش التزامن لكل بطاقة**: تقسيم نموذج بحجم `159.26 GB` على بطاقتين `2× 80 GB` يترك هامشًا ضيقًا جدًا للطلبات المتزامنة؛ فعّل `--kv-cache-dtype fp8` عندما يقترب الاستهلاك الإجمالي من 90% من VRAM.
3. **أمثلة تشغيل vLLM وSGLang**:
   ```bash
   # vLLM: تشغيل Qwen3-235B-A22B FP8 على 4x H100 80GB (TP=4)
   vllm serve Qwen/Qwen3-235B-A22B-FP8 \
     --tensor-parallel-size 4 \
     --max-model-len 32768 \
     --kv-cache-dtype fp8

   # SGLang: تشغيل DeepSeek-R1 FP8 على 8x H200 141GB (TP=8)
   python3 -m sglang.launch_server \
     --model-path deepseek-ai/DeepSeek-R1 \
     --tp 8 \
     --context-length 32768
   ```

---

## 3. خطّط لنشر Multi-GPU الخاص بك

- **حاسبة VRAM التفاعلية (6 لغات منها العربية):** [https://cloudgpu.app/ar/gpu-vram-calculator](https://cloudgpu.app/ar/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **فئات استئجار بطاقات GPU:** [RTX 4090 (24GB)](https://cloudgpu.app/ar/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/ar/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/ar/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ar/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/ar/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/ar/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/ar/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **الأسعار (فوترة بالدقيقة، بحد أدنى دقيقة واحدة، تتوقف الفوترة فور إنهاء النسخة):** [https://cloudgpu.app/ar/pricing](https://cloudgpu.app/ar/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **توفّر بطاقات GPU الفعلي:** [https://cloudgpu.app/ar/deploy](https://cloudgpu.app/ar/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*تُدار وتُحدّث بواسطة **فريق CloudGPU** (`https://cloudgpu.app`).*
