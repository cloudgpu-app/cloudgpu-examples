# LLM इन्फ़रेंस और फ़ाइन-ट्यूनिंग के लिए CUDA Out-of-Memory (OOM) ट्रबलशूटिंग गाइड (2026)

[← डेटासेट README पर वापस जाएं (हिन्दी)](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache और FP8 KV गाइड (हिन्दी)](./KV-CACHE-VRAM-GUIDE.hi.md) | [vLLM / Ollama / SGLang साइज़िंग (हिन्दी)](./VLLM-OLLAMA-SGLANG-SIZING.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। अधिकांश `torch.cuda.OutOfMemoryError` या vLLM `No available memory for the cache blocks` त्रुटियाँ चार पूर्वानुमेय कारणों में से किसी एक के कारण होती हैं: **डिफ़ॉल्ट अधिकतम कॉन्टेक्स्ट बहुत अधिक होना**, **कॉन्करेंसी के तहत FP16 KV cache**, **गलत वेट प्रेसिशन**, या **मल्टी-GPU टेंसर पैरेललिज़्म (Tensor Parallelism) सक्रिय न होना**।

नीचे दिए गए सभी VRAM आँकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`) से लिए गए हैं, जिसका पुनरुत्पादनीय सूत्र है: `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`।

---

## 1. त्वरित मैट्रिक्स: OOM लक्षण → मूल कारण → समाधान

| त्रुटि / लक्षण | सबसे आम कारण | तत्काल Flag / कॉन्फ़िग सुधार | GPU टियर कब बढ़ाएं |
|---|---|---|---|
| मॉडल लोड होते ही `CUDA out of memory` | मॉडल वेट्स + रनटाइम ओवरहेड एकल GPU VRAM से अधिक हैं (उदाहरण: 48 GB कार्ड पर Llama 3.3 70B FP8 = **75.13 GB** बेस) | FP16 से FP8/INT8 या INT4/AWQ/GPTQ पर स्विच करें (`--quantization awq_marlin` / `fp8`) | यदि INT4 वेट्स + ओवरहेड भी एकल कार्ड VRAM से अधिक हों (उदाहरण: DeepSeek-R1 INT4 = **353.81 GB** → 8× 48GB / 8× 80GB) |
| vLLM `ValueError: The model's max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache` | डिफ़ॉल्ट `--max-model-len` 24 GB–48 GB कार्ड पर 128K KV cache आरक्षित करने का प्रयास करता है | `--max-model-len 16384` या `32768` सेट करें और `--kv-cache-dtype fp8` सक्षम करें | यदि वर्कलोड को वास्तव में पूर्ण 128K कॉन्टेक्स्ट चाहिए (उदाहरण: Gemma 3 27B INT4 128K = **77.39 GB** → [80 GB A100/H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
| केवल तब OOM जब 3–4 उपयोगकर्ता एक साथ प्रॉम्प्ट भेजते हैं | कॉन्करेंट KV cache बैच साइज़ के साथ रैखिक रूप से बढ़ता है (उदाहरण: 32K पर Qwen3-14B INT4, concurrency=4 = **28.77 GB** FP16 KV) | `--kv-cache-dtype fp8` सक्षम करें (Qwen3-14B को **18.77 GB** तक कम करता है), `--max-num-seqs` घटाएं, या `--gpu-memory-utilization 0.90` सेट करें | जब FP8 KV + लक्षित कॉन्करेंसी अभी भी कार्ड VRAM से अधिक हो → 24 GB से [48 GB L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) या [80 GB H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर जाएं |
| QLoRA / LoRA फ़ाइन-ट्यूनिंग के दौरान OOM | बड़ा `micro_batch_size`, लंबा `seq_len`, या *gradient checkpointing* अक्षम होना | `gradient_checkpointing=True`, `per_device_train_batch_size=1`, `optim="paged_adamw_8bit"`, और FlashAttention-2 सेट करें | 70B–72B QLoRA के लिए ~46–56 GB चाहिए → [80 GB A100/H100](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4); BF16 LoRA 70B के लिए मल्टी-GPU चाहिए |

---

## 2. हार्डवेयर बदले बिना OOM रोकने के लिए सटीक इंजन फ़्लैग्स

### vLLM
```bash
vllm serve <model_id> \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4
```
- **यह क्यों काम करता है:** `--kv-cache-dtype fp8` KV cache VRAM को **50%** कम कर देता है (उदाहरण: 128K पर Llama 3.3 70B **78.06 GB** से घटकर **58.06 GB** हो जाता है; 32K concurrency=4 पर Qwen3-14B **28.77 GB** से घटकर **18.77 GB** हो जाता है)।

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
- **यह क्यों काम करता है:** `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0` FP16 की तुलना में KV cache मेमोरी को आधा कर देता है, जिससे 24 GB कार्ड ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) पर चुपचाप होने वाली CPU लेयर ऑफ़लोडिंग रुक जाती है।

---

## 3. डिप्लॉय करने से पहले अपना सटीक VRAM हेडरूम सत्यापित करें

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (हिन्दी सहित 6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU रेंटल टियर:** [RTX 4090 (24GB)](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **मूल्य निर्धारण (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
