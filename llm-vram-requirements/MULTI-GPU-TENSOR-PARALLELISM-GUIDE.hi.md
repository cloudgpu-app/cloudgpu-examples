# मल्टी-GPU टेंसर पैरेललिज़्म (TP=2 / TP=4 / TP=8) VRAM विभाजन और साइज़िंग गाइड (2026)

[← डेटासेट README पर वापस जाएं (हिन्दी)](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [मल्टी-GPU गाइड (हिन्दी)](./MULTI-GPU-GUIDE.hi.md) | [OOM समाधान (हिन्दी)](./VRAM-OOM-TROUBLESHOOTING-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। जब किसी मॉडल के वेट्स + KV cache + रनटाइम ओवरहेड एकल GPU की VRAM क्षमता से अधिक हो जाते हैं, तो **टेंसर पैरेललिज़्म (Tensor Parallelism, TP)** मॉडल वेट्स और KV cache को `2×`, `4×`, या `8×` GPU पर समान रूप से विभाजित करता है ताकि प्रत्येक कार्ड `1/TP` वेट्स और KV cache तथा स्थानीय रनटाइम ओवरहेड संभाल सके।

नीचे दिए गए सभी आँकड़े सीधे हमारे **300-पंक्ति मल्टी-GPU साइज़िंग मैट्रिक्स** (`open_llm_vram_multi_gpu.csv`, 32K कॉन्टेक्स्ट, concurrency = 1) से लिए गए हैं, जिसका पुनरुत्पादनीय सूत्र है: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`।

---

## 1. प्रमुख मॉडल: सटीक TP=2 / TP=4 / TP=8 GPU संख्या मैट्रिक्स (32K कॉन्टेक्स्ट)

| मॉडल | प्रेसिशन | कुल VRAM (GB) | RTX 4090 (24GB) | RTX 5090 (32GB) | L40S (48GB) | H100 (80GB) | H200 (141GB) | B200 (192GB) | मॉडल VRAM पेज |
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

## 2. टेंसर पैरेललिज़्म (TP) के व्यावहारिक नियम

1. **हमेशा 2 की घात (`2`, `4`, `8`) चुनें**: अटेंशन हेड्स (और GQA KV हेड्स) `tensor_parallel_size` से समान रूप से विभाजित होने चाहिए। अधिकांश 70B–671B ओपन-वेट मॉडल 8 KV हेड्स का उपयोग करते हैं, जिससे `TP=2`, `TP=4`, और `TP=8` साफ़-सुथरे विभाजक बनते हैं।
2. **प्रति-GPU ओवरहेड और कॉन्करेंसी हेडरूम जोड़ें**: `159.26 GB` मॉडल को `2× 80 GB` GPU पर विभाजित करने से कॉन्करेंट अनुरोधों के लिए बहुत कम हेडरूम बचता है; जब कुल उपयोग 90% VRAM के करीब हो तो `--kv-cache-dtype fp8` सक्षम करें।
3. **vLLM और SGLang लॉन्च उदाहरण**:
   ```bash
   # vLLM: 4x H100 80GB (TP=4) पर Qwen3-235B-A22B FP8 चलाएं
   vllm serve Qwen/Qwen3-235B-A22B-FP8 \
     --tensor-parallel-size 4 \
     --max-model-len 32768 \
     --kv-cache-dtype fp8

   # SGLang: 8x H200 141GB (TP=8) पर DeepSeek-R1 FP8 चलाएं
   python3 -m sglang.launch_server \
     --model-path deepseek-ai/DeepSeek-R1 \
     --tp 8 \
     --context-length 32768
   ```

---

## 3. अपने मल्टी-GPU डिप्लॉयमेंट की योजना बनाएं

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU रेंटल टियर:** [RTX 4090 (24GB)](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
