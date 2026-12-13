# ओपन-वेट LLM क्वांटाइज़ेशन VRAM गाइड: FP16 बनाम INT8 बनाम INT4 (2026)

[← हिन्दी डेटासेट कार्ड पर वापस जाएँ](./README.hi.md) | [English Version](./QUANTIZATION-VRAM-GUIDE.md) | [इंटरैक्टिव VRAM कैलकुलेटर (हिन्दी)](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

हम **CloudGPU टीम** ([cloudgpu.app](https://cloudgpu.app/hi/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)) हैं। यह गाइड **100 ओपन-वेट LLM डेटासेट** (`open_llm_vram_dataset.csv`) के आधार पर बताती है कि वेट क्वांटाइज़ेशन (**FP16/BF16 16-bit** बनाम **FP8/INT8 8-bit** बनाम **INT4/AWQ/GPTQ/Q4 4-bit**) GPU VRAM को कितना कम करता है और 24 GB / 48 GB / 80 GB सिंगल GPU में कितने मॉडल फ़िट होते हैं।

---

## 1. INT4 क्वांटाइज़ेशन से कुल VRAM 75% कम क्यों नहीं होता?

सभी आँकड़े [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) के समान फ़ॉर्मूले पर आधारित हैं:

$$\text{Total VRAM (GB)} = \underbrace{\frac{\text{Params} \times \text{Bits}}{8}}_{\text{Weights}} + \text{KV Cache} + \underbrace{1.0 + 0.05 \times \text{Weights}}_{\text{Runtime Overhead}}$$

- **वेट्स** बिट-चौड़ाई के साथ रैखिक रूप से घटते हैं (INT8 = FP16 का 50%; INT4 = FP16 का 25%)।
- केवल वेट क्वांटाइज़ेशन में **KV Cache अपरिवर्तित** रहता है।
- **रनटाइम ओवरहेड** (`1.0 GB + 5% × वेट्स`) वेट्स के साथ घटता है लेकिन न्यूनतम `1.0 GB` बना रहता है।

---

## 2. 100 में से कितने मॉडल 24 GB / 48 GB / 80 GB में फ़िट होते हैं? (32K कॉन्टेक्स्ट, Concurrency = 1)

| प्रेसिशन | ≤ 24 GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | ≤ 48 GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | ≤ 80 GB ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 35 / 100 | 52 / 100 | 73 / 100 |
| **FP8 / INT8 (8-bit)** | 49 / 100 (+14) | 75 / 100 (+23) | 77 / 100 (+4) |
| **INT4 / AWQ / GPTQ / Q4 (4-bit)** | 61 / 100 (+26 vs FP16) | 77 / 100 (+25 vs FP16) | 89 / 100 (+16 vs FP16) |

---

## 3. 10 लोकप्रिय मॉडलों के लिए FP16 बनाम INT8 बनाम INT4 तुलना (32K कॉन्टेक्स्ट, Concurrency = 1)

| मॉडल | पैरामीटर | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / AWQ / Q4 (GB) | KV Cache (32K) | बचत FP16 → INT4 | मॉडल VRAM पेज |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1** | 671.0B | 1,412.24 | 707.69 | 355.42 | 2.14 GB | 1,056.82 GB (74.8%) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B Instruct** | 405.0B | 867.25 | 442.00 | 229.38 | 15.75 GB | 637.87 GB (73.6%) | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 500.38 | 253.62 | 130.25 | 5.88 GB | 370.13 GB (74.0%) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 248.53 | 125.89 | 64.57 | 2.25 GB | 183.96 GB (74.0%) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B Instruct** | 70.6B | 159.26 | 85.13 | 48.06 | 10.00 GB | 111.20 GB (69.8%) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 32.8B | 77.88 | 43.44 | 26.22 | 8.00 GB | 51.66 GB (66.3%) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 27.4B | 74.04 | 45.27 | 30.88 | 15.50 GB | 43.16 GB (58.3%) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Mistral Small 3.1 24B** | 24.0B | 56.40 | 31.20 | 18.60 | 5.00 GB | 37.80 GB (67.0%) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 14.8B | 37.08 | 21.54 | 13.77 | 5.00 GB | 23.31 GB (62.9%) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 8.03B | 21.86 | 13.43 | 9.22 | 4.00 GB | 12.64 GB (57.8%) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |

---

## 4. क्वांटाइज़ेशन प्रश्नों के सीधे उत्तर

### क्या Llama 3.3 70B INT4 सिंगल 48 GB GPU पर चल सकता है?
**8K कॉन्टेक्स्ट पर: हाँ (40.56 GB)। 32K कॉन्टेक्स्ट पर: यह 48 GB से 0.06 GB अधिक (48.06 GB) है।** FP8 KV Cache सक्षम करें, कॉन्टेक्स्ट थोड़ा कम करें, या सिंगल 80 GB GPU ([A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) का उपयोग करें।

### क्या Qwen3-32B INT4 या Gemma 3 27B INT4 सिंगल 24 GB RTX 4090 पर फ़िट होते हैं?
**8K पर: दोनों फ़िट होते हैं** (20.22 GB और 19.26 GB)। **32K पर: दोनों 24 GB से अधिक हैं** (26.22 GB और 30.88 GB) और 32 GB RTX 5090 या 48 GB L40S की आवश्यकता होती है।

### INT4 में कौन सा 100B+ मॉडल सिंगल 80 GB GPU में फ़िट होता है?
**GPT-OSS-120B (116.8B MoE) को INT4 @ 32K पर केवल 64.57 GB** चाहिए, जिससे सिंगल 80 GB GPU (A100 80GB / H100) में 15.43 GB स्पेस बचता है।

---

## 5. CloudGPU पर मूल्य और उपलब्धता

CloudGPU **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** प्रदान करता है। नवीनतम मूल्य [/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) और रियल-टाइम GPU उपलब्धता [/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) पर देखें।

*रखरखाव: **CloudGPU टीम** (`https://cloudgpu.app`)।*
