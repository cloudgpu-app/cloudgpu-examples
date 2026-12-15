# Qwen3 संपूर्ण परिवार VRAM और GPU डिप्लॉयमेंट गाइड (Dense 0.6B–32B और MoE 30B–480B, 2026)

[← डेटासेट README पर वापस जाएँ](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM गाइड](./MOE-VRAM-GUIDE.hi.md) | [कोडिंग LLM VRAM गाइड](./CODING-LLM-VRAM-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) हैं। **Qwen3** परिवार में **Dense मॉडल (0.6B–32B)** और **Mixture-of-Experts (MoE) मॉडल** (`Qwen3-30B-A3B`, `Qwen3-235B-A22B`, `Qwen3-Coder-480B-A35B`) दोनों शामिल हैं। ध्यान रखें कि MoE मॉडल केवल सक्रिय पैरामीटर नहीं, बल्कि **सभी कुल पैरामीटर** VRAM में लोड करते हैं, इसलिए GPU चयन कुल पैरामीटर संख्या के आधार पर किया जाता है।

नीचे दिए गए सभी आंकड़े सीधे हमारे **100-मॉडल ओपन-वेट डेटासेट** (`open_llm_vram_dataset.csv`, सिंगल-यूज़र, `कुल VRAM = वेट्स + KV कैश + 1.0 GB + 5% × वेट्स`) से लिए गए हैं।

---

## 1. Qwen3 Dense और MoE VRAM मैट्रिक्स (8K और 32K कॉन्टेक्स्ट)

| मॉडल | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | अनुशंसित GPU कॉन्फ़िगरेशन | समर्पित VRAM पेज |
|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | **4.22** | **7.60** | 6.33 | 9.70 | 10.53 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-4b](https://cloudgpu.app/vram/qwen3-4b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | 1× 24GB ([RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B (Dense)** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 1× 32GB ([RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 1× 48GB ([L40S](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | **249.22** | **253.62** | 495.97 | 1× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 2× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 2× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **254.94** | **260.75** | **506.94** | **512.75** | 1010.94 | 2× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), INT4) / 4× 141GB ([H200](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) / 4× 192GB ([B200](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4), FP8) | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाओं में):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **बिलिंग और मूल्य (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **रियल-टाइम GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app/hi/rent-gpu`) द्वारा अनुरक्षित।*
