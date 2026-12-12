# 多模态视觉语言模型（VLM）显存指南：Qwen2.5-VL、InternVL3、Gemma 3、Llama 4 与 LLaVA（2026）

[← 返回中文数据集卡片](./README.zh.md) | [English Version](./VLM-VRAM-GUIDE.md) | [在线显存计算器（中文）](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

我们是 **CloudGPU 团队**（[cloudgpu.app](https://cloudgpu.app/zh/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。多模态视觉语言模型（VLM）结合了语言主干与视觉编码器。高分辨率图片、多页文档 OCR 与视频帧会展开成数百至数千个视觉 Token，因此生产环境按 **32K 上下文** 评估显存比 8K 更贴近实际。

以下所有数字均直接来自公开的 **100 模型开源数据集**（`open_llm_vram_dataset.csv`），计算口径与官网 [CloudGPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) 完全一致（`总显存 = 权重 + KV Cache + 1 GB + 权重的 5%`）。

---

## 1. 12 个开源 VLM 显存需求矩阵（8K / 32K 上下文，并发 = 1）

| VLM 模型 | 参数量 | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 专属显存拆解页 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama 4 Maverick (17B×128E)** | 400.0B | 212.50 | 422.50 | 842.50 | 217.00 | 427.00 | 847.00 | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **Llama 4 Scout (17B×16E)** | 109.0B | 59.73 | 116.95 | 231.40 | 64.22 | 121.45 | 235.90 | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **InternVL3 78B** | 78.0B | 44.45 | 85.40 | 167.30 | 51.95 | 92.90 | 174.80 | [/vram/internvl3-78b](https://cloudgpu.app/vram/internvl3-78b) |
| **Qwen2.5-VL 72B Instruct** | 73.4B | 42.04 | 80.57 | 157.64 | 49.54 | 88.07 | 165.14 | [/vram/qwen2-5-vl-72b](https://cloudgpu.app/vram/qwen2-5-vl-72b) |
| **LLaVA 1.6 34B** | 34.8B | 21.14 | 39.41 | 75.95 | 26.77 | 45.04 | 81.58 | [/vram/llava-1-6-34b](https://cloudgpu.app/vram/llava-1-6-34b) |
| **Qwen2.5-VL 32B Instruct** | 33.5B | 20.59 | 38.17 | 73.35 | 26.59 | 44.17 | 79.35 | [/vram/qwen2-5-vl-32b](https://cloudgpu.app/vram/qwen2-5-vl-32b) |
| **Gemma 3 27B IT** | 27.4B | 19.26 | 33.64 | 62.41 | 30.88 | 45.27 | 74.04 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Pixtral 12B** | 12.4B | 8.76 | 15.27 | 28.29 | 12.51 | 19.02 | 32.04 | [/vram/pixtral-12b](https://cloudgpu.app/vram/pixtral-12b) |
| **Gemma 3 12B** | 12.2B | 10.40 | 16.81 | 29.62 | 19.41 | 25.81 | 38.62 | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen2.5-VL 7B Instruct** | 8.3B | 5.79 | 10.15 | 18.87 | 7.11 | 11.46 | 20.18 | [/vram/qwen2-5-vl-7b](https://cloudgpu.app/vram/qwen2-5-vl-7b) |
| **InternVL3 8B** | 8.1B | 5.69 | 9.94 | 18.45 | 7.00 | 11.25 | 19.76 | [/vram/internvl3-8b](https://cloudgpu.app/vram/internvl3-8b) |
| **Gemma 3 4B** | 4.3B | 4.32 | 6.58 | 11.09 | 7.51 | 9.77 | 14.28 | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |

*说明：视觉编码器激活值与多图预处理缓存会额外占用少量显存；在 vLLM / SGLang 跑高分辨率多图或文档 OCR 批量推理时，建议保留 10–15% 显存余量或直接按 32K 上下文选卡。*

---

## 2. 高频 VLM 显存问题直接答案

### 跑 Qwen2.5-VL 72B 和 InternVL3 78B 需要多大显存？
**直接答案：**
- **Qwen2.5-VL 72B Instruct（73.4B）：** **INT4** 需 **42.04 GB**（8K）至 **49.54 GB**（32K），**INT8/FP8** 需 **80.57–88.07 GB**，**FP16** 需 **157.64–165.14 GB**。32K 单卡部署建议选 **80 GB 显卡**（[A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）跑 INT4，或 **141 GB H200** 跑 INT8/FP8。
- **InternVL3 78B（78.0B）：** **INT4** 需 **44.45 GB**（8K）至 **51.95 GB**（32K），**INT8/FP8** 需 **85.40–92.90 GB**，**FP16** 需 **167.30–174.80 GB**。

### 单张 24 GB（RTX 4090）、32 GB（RTX 5090）、48 GB（L40S）分别能跑哪些 VLM？
**直接答案：**
- **24 GB（[RTX 4090](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 可满精度 **FP16 跑 32K** 的 **Qwen2.5-VL 7B（20.18 GB）** 与 **InternVL3 8B（19.76 GB）**，**INT8 跑 32K** 的 **Pixtral 12B（19.02 GB）**，以及 **INT4 跑 8K** 的 **Qwen2.5-VL 32B（20.59 GB）** / **Gemma 3 27B IT（19.26 GB）**。
- **32 GB（RTX 5090）：** 单卡解锁 **Qwen2.5-VL 32B（26.59 GB）**、**LLaVA 1.6 34B（26.77 GB）** 和 **Gemma 3 27B IT（30.88 GB）** 的完整 **32K INT4**。
- **48 GB（[L40S](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 单卡可跑 **Qwen2.5-VL 32B（44.17 GB）**、**LLaVA 1.6 34B（45.04 GB）**、**Gemma 3 27B IT（45.27 GB）** 的 **32K INT8/FP8**，或 **Qwen2.5-VL 72B（42.04 GB）** 的 **8K INT4**。

### Llama 4 Scout（109B）能单卡跑吗？
**直接答案：** 可以。**Llama 4 Scout（109B MoE）** 在 **INT4** 下需 **59.73 GB**（8K）至 **64.22 GB**（32K），单张 **80 GB 显卡**（A100 80GB / H100）即可运行；**INT8/FP8** 需 **116.95–121.45 GB**，可装进单张 **141 GB H200**。

---

## 3. 在 CloudGPU 查看显卡与计费

CloudGPU 支持**按分钟计费（1 分钟起，销毁即停止计费）**。实时价格见 [/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)，实时可用库存以 [/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) 为准。

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
