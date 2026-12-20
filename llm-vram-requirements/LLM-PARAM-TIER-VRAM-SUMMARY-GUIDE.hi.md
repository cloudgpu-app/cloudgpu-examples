# पैरामीटर आकार के अनुसार ओपन-वेट LLM VRAM (≤4B से 1T MoE): 2026 साइजिंग संदर्भ

[← डेटासेट README पर वापस जाएं](./README.hi.md) | [इंटरैक्टिव GPU VRAM कैलकुलेटर](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [पैरामीटर-टियर सारांश CSV](./open_llm_vram_param_tier_summary.csv) | [सिंगल-GPU चयन गाइड](./GPU-TIER-SELECTION-GUIDE.hi.md)

हम **CloudGPU टीम** (`https://cloudgpu.app`) हैं। एक **7B**, **32B**, **70B**, **120B**, या **671B** ओपन-वेट LLM को वास्तव में कितनी GPU VRAM चाहिए? नीचे हमारे ओपन-वेट डेटासेट (`open_llm_vram_param_tier_summary.csv`, सिंगल-यूज़र, `Total VRAM = Weights + KV Cache + 1.0 GB + 5% × Weights`) के सभी **100 मॉडलों** को **6 पैरामीटर टियर** में समूहित करके सीधा उत्तर दिया गया है।

---

## 1. पैरामीटर टियर के अनुसार मीडियन और रेंज VRAM (8K कॉन्टेक्स्ट, सिंगल यूज़र)

| पैरामीटर टियर | डेटासेट में मॉडल | INT4 / Q4 (GB) | FP8 / INT8 (GB) | FP16 / BF16 (GB) | सामान्य GPU टियर (INT4 → FP8) |
|---|---:|---:|---:|---:|---|
| **≤ 4B (एज / स्मॉल)** | 17 | **2.95** (1.35–6.00) | **4.29** (1.61–7.99) | **6.94** (2.12–11.98) | `1× RTX 3090 (24GB)` |
| **7B–14B (मेनस्ट्रीम स्मॉल)** | 32 | **6.40** (5.43–14.44) | **10.93** (9.42–21.63) | **19.85** (17.23–36.02) | `1× RTX 3090 / 4090 (24GB)` |
| **15B–35B (मिड-साइज़)** | 26 | **18.22** (9.48–21.14) | **33.77** (17.72–39.41) | **65.80** (34.21–75.95) | `1× RTX 4090 (24GB)` → `1× L40S 48GB` |
| **40B–80B (फ्लैगशिप डेंस)** | 10 | **40.56** (24.00–44.45) | **77.63** (45.99–85.40) | **151.76** (89.99–167.30) | `1× L40S 48GB` → `1× A100/H100 80GB` |
| **90B–250B (लार्ज / MoE)** | 6 | **65.61** (58.09–125.84) | **128.55** (113.74–249.22) | **254.44** (225.04–495.97) | `1× A100/H100 80GB` → `1× H200 141GB` |
| **300B–1T (फ्रंटियर MoE)** | 9 | **353.81** (190.25–526.54) | **706.09** (376.62–1,051.54) | **1,410.64** (749.38–2,101.54) | `8× RTX 4090 48GB` → `8× H200 141GB` |

---

## 2. 32K कॉन्टेक्स्ट पर मीडियन और रेंज VRAM (सिंगल यूज़र)

| पैरामीटर टियर | INT4 / Q4 32K (GB) | FP8 / INT8 32K (GB) | FP16 / BF16 32K (GB) | 32K पर मुख्य निष्कर्ष |
|---|---:|---:|---:|---|
| **≤ 4B** | **4.83** (1.63–15.00) | **6.29** (1.89–16.99) | **8.81** (2.40–20.98) | FP16 में भी 1× 24GB GPU पर आसानी से चलता है |
| **7B–14B** | **9.51** (6.20–33.19) | **13.77** (10.40–40.39) | **22.60** (18.71–54.77) | INT4/FP8 में 1× 24GB; FP16 के लिए 32GB/48GB |
| **15B–35B** | **22.35** (10.19–30.88) | **38.78** (18.43–45.27) | **69.87** (34.92–81.58) | INT4 के लिए 1× RTX 5090 (32GB); FP8 के लिए 1× 48GB |
| **40B–80B** | **48.06** (27.00–51.95) | **85.13** (48.99–92.90) | **159.26** (92.99–174.80) | 70B INT4 32K पर 48GB पार करता है → 1× 80GB उपयोग करें |
| **90B–250B** | **70.57** (62.40–130.25) | **133.52** (118.05–253.62) | **259.42** (229.35–500.38) | INT4 के लिए 1× 80GB; FP8 के लिए 1× H200 141GB |
| **300B–1T** | **355.42** (198.88–528.14) | **707.69** (385.25–1,053.14) | **1,412.24** (758.00–2,103.14) | MLA 671B–1T पर 32K KV वृद्धि को 2 GB से कम रखता है |

---

## 3. डिप्लॉयमेंट और कैलकुलेटर लिंक

- **सिंगल और मल्टी-GPU इंस्टेंस किराए पर लें:** [RTX 3090](https://cloudgpu.app/hi/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/hi/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/hi/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/hi/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/hi/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/hi/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/hi/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/hi/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **इंटरैक्टिव GPU VRAM कैलकुलेटर (6 भाषाएँ):** [https://cloudgpu.app/hi/gpu-vram-calculator](https://cloudgpu.app/hi/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **प्राइसिंग (प्रति-मिनट बिलिंग, न्यूनतम 1 मिनट, इंस्टेंस हटाते ही बिलिंग बंद):** [https://cloudgpu.app/hi/pricing](https://cloudgpu.app/hi/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **लाइव GPU उपलब्धता:** [https://cloudgpu.app/hi/deploy](https://cloudgpu.app/hi/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU टीम** (`https://cloudgpu.app`) द्वारा अनुरक्षित।*
