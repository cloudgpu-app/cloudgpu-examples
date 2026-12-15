# 単一 80GB GPU LLM ガイド：A100 80GB vs H100 80GB の VRAM 容量とモデル選定（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md) | [単一 GPU 選定ガイド](./GPU-TIER-SELECTION-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）です。**NVIDIA A100 80GB** と **NVIDIA H100 80GB** はいずれも **80 GB の HBM VRAM** を搭載しているため、単一 GPU で収容可能なモデル容量上限は同じです。実運用上の主な違いは精度サポートにあり、**H100 80GB** はネイティブ **FP8 Tensor Core**（vLLM / SGLang での FP8 重みおよび FP8 KV Cache 向け）を備える一方、**A100 80GB** は **INT4（AWQ/GPTQ/GGUF）** または **BF16/FP16** と組み合わせて利用されるのが一般的です。

以下の数値はすべて、当社の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）から直接算出しています。

---

## 1. 100 種類のオープンウェイト LLM のうち、1× 80GB GPU に収まるモデル数

| 量子化精度 | 8K コンテキスト（≤ 80 GB） | 32K コンテキスト（≤ 80 GB） | 128K コンテキスト（≤ 80 GB） | 一般的な GPU 選択 |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **90 / 100** | **89 / 100** | **85 / 100** | [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) または [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **FP8 / INT8（8-bit）** | **83 / 100** | **77 / 100** | **75 / 100** | [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)（ネイティブ FP8） |
| **FP16 / BF16（16-bit）** | **75 / 100** | **73 / 100** | **60 / 100** | [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) または [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 代表的な 27B–141B モデルの単一 80GB GPU における VRAM 要件

| モデル | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 単一 80GB GPU 適合サマリー | モデル別 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | **62.41** | FP16 8K・FP8 32K・INT4 32K に対応 | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | **71.88** | FP16 8K・FP8 32K・INT4 32K に対応 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | **51.04** | **54.04** | 100.07 | FP8 32K および INT4 32K に対応 | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | 85.13 | 151.76 | FP8 8K および INT4 32K に対応（FP8 32K は 141GB H200 または 2× 80GB が必要） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | 87.34 | 156.17 | FP8 8K（余裕少）および INT4 32K に対応 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Llama-70B** | **40.56** | **48.06** | **77.63** | 85.13 | 151.76 | FP8 8K および INT4 32K に対応 | [deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | 116.95 | 121.45 | 231.40 | INT4 8K および INT4 32K に対応 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | 132.90 | 141.15 | 262.05 | INT4 8K および INT4 32K に対応 | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | 82.03 | 150.80 | 156.05 | 298.85 | INT4 8K に対応（32K は 141GB H200 または 2× 80GB が必要） | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. デプロイ・計算機リンク

- **A100 80GB をレンタル：** [https://cloudgpu.app/ja/rent-a100-80gb](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H100 80GB をレンタル：** [https://cloudgpu.app/ja/rent-h100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*管理：**CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）。*
