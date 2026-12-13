# LoRA और QLoRA फाइन-ट्यूनिंग के लिए LLM VRAM गाइड (2026)

> **CloudGPU टीम द्वारा अनुरक्षित** · इस डेटासेट से सीधे निकाला गया: [`llm-vram-requirements.json`](./llm-vram-requirements.json) (60+ ओपन-वेट मॉडल)।
> कस्टम रैंक (`r`), बैच साइज़, और सीक्वेंस लेंथ के लिए इंटरैक्टिव कैलकुलेटर का उपयोग करें: [CloudGPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator) · [LoRA फाइन-ट्यूनिंग के लिए GPU रेंट करें](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning)

**अन्य भाषाएँ:** [English](./LORA-FINETUNING-VRAM-GUIDE.md) | [简体中文](./LORA-FINETUNING-VRAM-GUIDE.zh-CN.md) | [日本語](./LORA-FINETUNING-VRAM-GUIDE.ja.md) | [Bahasa Indonesia](./LORA-FINETUNING-VRAM-GUIDE.id.md) | [العربية](./LORA-FINETUNING-VRAM-GUIDE.ar.md)

---

## संक्षिप्त उत्तर: QLoRA बनाम LoRA बनाम फुल फाइन-ट्यूनिंग

फाइन-ट्यूनिंग के दौरान VRAM की खपत केवल मॉडल वेट्स से तय नहीं होती — इसमें **ट्रेनेबल पैरामीटर के ग्रेडिएंट्स**, **ऑप्टिमाइज़र स्टेट्स (जैसे AdamW / paged AdamW 8-bit)**, और **एक्टिवेशन मेमोरी** (जो बैच साइज़ और सीक्वेंस लेंथ के साथ बढ़ती है) शामिल होती हैं।

| विधि | बेस मॉडल प्रिसिजन | ट्रेनेबल वेट्स | सामान्य VRAM गुणक (FP16 बेस वेट्स के सापेक्ष) | प्रमुख उपयोग |
|---|---|---|---|---|
| **QLoRA (4-bit NF4 + LoRA)** | 4-bit (NF4) | ~0.5%–2% (LoRA एडेप्टर, BF16) | **~0.35×–0.50×** (4-bit वेट्स + एडेप्टर/ऑप्टिमाइज़र + एक्टिवेशन) | सिंगल 24 GB–80 GB GPU पर 8B–72B मॉडल फाइन-ट्यून करना |
| **LoRA (BF16 / FP16)** | 16-bit (BF16/FP16) | ~0.5%–2% (LoRA एडेप्टर, BF16) | **~1.20×–1.40×** (FP16 वेट्स + एडेप्टर/ऑप्टिमाइज़र + एक्टिवेशन) | जब 4-bit क्वांटाइज़ेशन के बिना उच्च सटीकता चाहिए |
| **फुल फाइन-ट्यूनिंग (BF16 + AdamW)** | 16-bit (BF16) | 100% | **~4.0×–5.0×+** (वेट्स + ग्रेडिएंट्स + FP32 मास्टर/ऑप्टिमाइज़र स्टेट्स) | बड़े मल्टी-GPU क्लस्टर पर पूर्ण डोमेन अनुकूलन |

> **नोट:** ऊपर दिए गए मान `r = 16`, `gradient_checkpointing = True`, `paged_adamw_8bit` (QLoRA) या `adamw_torch` (LoRA), `micro_batch_size = 1–2`, और `seq_len = 2048–4096` के सामान्य कॉन्फ़िगरेशन के लिए हैं। सीक्वेंस लेंथ या माइक्रो-बैच बढ़ाने पर एक्टिवेशन VRAM बढ़ता है।

---

## 8 प्रमुख मॉडल (8B–72B) के लिए QLoRA बनाम LoRA VRAM तालिका

नीचे दिए गए INT4 और FP16 वेट्स सीधे [`llm-vram-requirements.json`](./llm-vram-requirements.json) से लिए गए हैं। अनुमानित ट्रेनिंग VRAM में `gradient_checkpointing = True`, `r = 16`, `seq_len = 2048–4096`, और फ्रेमवर्क/CUDA ओवरहेड शामिल हैं।

| मॉडल | पैरामीटर | INT4 वेट्स (GB) | FP16 वेट्स (GB) | अनुमानित QLoRA (4-bit) VRAM | अनुमानित LoRA (BF16) VRAM | अनुशंसित सिंगल GPU (QLoRA) | अनुशंसित GPU (BF16 LoRA) | विवरण पेज |
|---|---:|---:|---:|---:|---:|---|---|---|
| **Llama 3.1 8B** | 8.03B | 4.01 | 16.06 | ~9–12 GB | ~22–26 GB | 24 GB (RTX 4090 / L4) | 48 GB (L40S) | [`/vram/llama-3.1-8b`](https://cloudgpu.app/vram/llama-3.1-8b) |
| **Qwen3-8B** | 8.20B | 4.10 | 16.40 | ~9–12 GB | ~22–26 GB | 24 GB (RTX 4090 / L4) | 48 GB (L40S) | [`/vram/qwen3-8b`](https://cloudgpu.app/vram/qwen3-8b) |
| **Qwen3-14B** | 14.80B | 7.40 | 29.60 | ~14–18 GB | ~38–44 GB | 24 GB (RTX 4090) | 48 GB (L40S) | [`/vram/qwen3-14b`](https://cloudgpu.app/vram/qwen3-14b) |
| **Mistral Small 3.1 24B** | 24.00B | 12.00 | 48.00 | ~20–24 GB | ~60–68 GB | 24–48 GB (L40S सुरक्षित) | 80 GB (A100 80GB / H100) | [`/vram/mistral-small-3.1-24b`](https://cloudgpu.app/vram/mistral-small-3.1-24b) |
| **Gemma 3 27B** | 27.40B | 13.70 | 54.80 | ~22–26 GB | ~68–76 GB | 48 GB (L40S) | 80 GB (A100 80GB / H100) | [`/vram/gemma-3-27b`](https://cloudgpu.app/vram/gemma-3-27b) |
| **Qwen3-32B** | 32.80B | 16.40 | 65.60 | ~24–30 GB | ~78–86 GB | 48 GB (L40S) | 80 GB (H100) या 2× 48 GB | [`/vram/qwen3-32b`](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | 70.60B | 35.30 | 141.20 | ~46–54 GB | ~165–185 GB | 80 GB (A100 80GB / H100) | 2×–4× 80 GB (FSDP / DeepSpeed) | [`/vram/llama-3.3-70b`](https://cloudgpu.app/vram/llama-3.3-70b) |
| **Qwen2.5-72B** | 72.70B | 36.35 | 145.40 | ~48–56 GB | ~170–190 GB | 80 GB (A100 80GB / H100) | 2×–4× 80 GB (FSDP / DeepSpeed) | [`/vram/qwen2.5-72b`](https://cloudgpu.app/vram/qwen2.5-72b) |

---

## VRAM बचाने के 5 व्यावहारिक उपाय (OOM से बचने के लिए)

1. **Gradient Checkpointing चालू करें (`gradient_checkpointing=True`)**: एक्टिवेशन मेमोरी में 60%–70% तक की कमी आती है, जबकि कंप्यूट समय में ~20%–30% की वृद्धि होती है।
2. **Micro-Batch Size छोटा रखें + Gradient Accumulation बढ़ाएँ**: `per_device_train_batch_size=1` और `gradient_accumulation_steps=16` का उपयोग करने से प्रभावी बैच साइज़ 16 रहता है, लेकिन पीक एक्टिवेशन VRAM न्यूनतम रहता है।
3. **8-bit Paged Optimizer (`paged_adamw_8bit`) का उपयोग करें**: ऑप्टिमाइज़र स्टेट्स की मेमोरी ~75% कम होती है और अचानक मेमोरी स्पाइक होने पर CPU RAM में पेजिंग हो जाती है।
4. **FlashAttention-2 / SDPA सक्षम करें**: लंबे सीक्वेंस (`4096+` टोकन) पर अटेंशन मेमोरी $O(N^2)$ से घटकर $O(N)$ हो जाती है।
5. **LoRA रैंक (`r`) को संतुलित रखें**: अधिकांश इंस्ट्रक्शन-ट्यूनिंग कार्यों के लिए `r = 16` या `r = 32` पर्याप्त होता है; `r = 128` करने से एडेप्टर और ऑप्टिमाइज़र मेमोरी अनावश्यक रूप से बढ़ती है।

---

## GPU टियर कैसे चुनें

- **24 GB टियर (जैसे RTX 4090 / L4)**: 8B–14B मॉडल की QLoRA फाइन-ट्यूनिंग के लिए उपयुक्त।
- **48 GB टियर ([L40S रेंट करें](https://cloudgpu.app/hi/rent-l40s))**: 24B–32B मॉडल की QLoRA फाइन-ट्यूनिंग और 8B–14B मॉडल की BF16 LoRA फाइन-ट्यूनिंग के लिए उपयुक्त।
- **80 GB टियर ([A100 80GB रेंट करें](https://cloudgpu.app/hi/rent-a100-80gb) / [H100 रेंट करें](https://cloudgpu.app/hi/rent-h100))**: 70B–72B मॉडल की सिंगल-GPU QLoRA फाइन-ट्यूनिंग और 24B–32B मॉडल की BF16 LoRA फाइन-ट्यूनिंग के लिए उपयुक्त।

CloudGPU पर **प्रति-मिनट बिलिंग (न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद)** के साथ GPU रेंट किए जा सकते हैं:
- सभी GPU विकल्प: [CloudGPU GPU रेंटल](https://cloudgpu.app/hi/rent-gpu)
- वर्तमान दरें देखें: [मूल्य निर्धारण (Pricing)](https://cloudgpu.app/hi/pricing)
- लाइव उपलब्धता और डिप्लॉयमेंट: [अभी डिप्लॉय करें (Deploy)](https://cloudgpu.app/hi/deploy)
- इंटरैक्टिव अनुमान: [GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator)

---

## इस डेटासेट को कैसे उद्धृत (Cite) करें

```bibtex
@misc{cloudgpu_llm_vram_dataset_2026,
  author       = {{CloudGPU टीम}},
  title        = {Open-Weight LLM VRAM Requirements Dataset (2026)},
  year         = {2026},
  howpublished = {\url{https://github.com/cloudgpu-app/cloudgpu-examples/tree/main/llm-vram-requirements}},
  note         = {इंटरैक्टिव कैलकुलेटर: \url{https://cloudgpu.app/hi/gpu-vram-calculator}}
}
```
