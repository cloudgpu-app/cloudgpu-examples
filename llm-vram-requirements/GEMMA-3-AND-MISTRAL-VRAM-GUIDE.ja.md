# Gemma 3 & Mistral / Mixtral 全ファミリー VRAM・GPU 選定ガイド（4B–141B MoE、2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM ガイド](./MOE-VRAM-GUIDE.ja.md) | [単一 GPU 選定ガイド](./GPU-TIER-SELECTION-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）です。**Google Gemma 3**（4B / 12B / 27B）および **Mistral / Mixtral**（7B / 12B / 24B / 46.7B MoE / 123B / 141B MoE）は、単一 GPU および 2× GPU インスタンスで広く利用されています。**Gemma 3** は 32K コンテキスト時の KV Cache 消費が同規模の Mistral モデルより大きい点、また **Mixtral 8x7B** と **Mixtral 8x22B** はすべての総パラメータを VRAM にロードする点に注意してください。

以下の数値はすべて、当社の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）から直接算出しています。

---

## 1. Gemma 3 & Mistral / Mixtral VRAM マトリクス（8K・32K コンテキスト）

| モデル | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 推奨 GPU 構成 | モデル別 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Gemma 3 4B** | **4.32** | **7.51** | 6.58 | 9.77 | 11.09 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 12B** | **10.40** | **19.41** | 16.81 | 25.81 | 29.62 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8 32K） | [gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4 8K）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4 32K）/ 1× 48GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral 7B Instruct v0.3** | **5.81** | **8.81** | 9.61 | 12.61 | 17.23 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [mistral-7b](https://cloudgpu.app/vram/mistral-7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral NeMo 12B** | **8.65** | **12.40** | 15.06 | 18.81 | 27.87 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4/FP8）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP16 8K） | [mistral-nemo-12b](https://cloudgpu.app/vram/mistral-nemo-12b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Small 3.1 24B** | **14.85** | **18.60** | 27.45 | 31.20 | 52.65 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x7B (46.7B MoE)** | **26.52** | **29.52** | 51.04 | 54.04 | 100.07 | 1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 1× 80GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | **141.15** | 262.05 | 1× 80GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 1× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8 8K）/ 1× 192GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8 32K） | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | **150.80** | **156.05** | 298.85 | 1× 80GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4 8K）/ 1× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4 32K）/ 1× 192GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. デプロイ・計算機リンク

- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*管理：**CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）。*
