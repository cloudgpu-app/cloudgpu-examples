# 主要オープンウェイト LLM VRAM 横断比較：DeepSeek-R1 vs Qwen3-235B vs Llama 3.3 70B vs Gemma 3 27B（2026）

[← データセット README に戻る（日本語）](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM FAQ（日本語）](./AI-CITATION-FAQ.ja.md) | [テンソル並列 TP（日本語）](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。主要オープンウェイト LLM を比較する開発チームは、GPU ティアを選ぶ前に **8K**・**32K**・**128K** の各コンテキスト長における正確な VRAM 消費量を横並びで確認する必要があります。

以下の数値はすべて、当社の **100 モデルオープンウェイトデータセット**（`open_llm_vram_dataset.csv`、同時実行数 = 1）から直接抽出した再現可能な計算値（`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）です。

---

## 1. 主要モデル VRAM 横断比較表（INT4 / FP8 / FP16 × 8K / 32K / 128K）

| モデル（アーキテクチャ） | 精度 | 8K コンテキスト (GB) | 32K コンテキスト (GB) | 128K コンテキスト (GB) | 最小 GPU 構成（8K → 128K） | モデル別 VRAM ページ |
|---|---|---|---|---|---|---|
| **Gemma 3 27B**（Dense, GQA） | INT4 / Q4 | **19.26** | **30.88** | **77.39** | 1× 24GB → 1× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B**（Dense, GQA） | FP8 / INT8 | **33.64** | **45.27** | **91.77** | 1× 48GB → 1× 141GB / 2× 48GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B**（Dense, GQA） | FP16 / BF16 | **62.41** | **74.04** | **120.54** | 1× 80GB → 1× 141GB / 2× 80GB | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B**（Dense, GQA） | INT4 / Q4 | **40.56** | **48.06** | **78.06** | 1× 48GB → 1× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B**（Dense, GQA） | FP8 / INT8 | **77.63** | **85.13** | **115.13** | 1× 80GB → 1× 141GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B**（Dense, GQA） | FP16 / BF16 | **151.76** | **159.26** | **189.26** | 1× 192GB / 2× 80GB | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B**（MoE） | INT4 / Q4 | **125.84** | **130.25** | **147.88** | 1× 141GB / 2× 80GB → 1× 192GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B**（MoE） | FP8 / INT8 | **249.22** | **253.62** | **271.25** | 2× 141GB / 4× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B**（MoE） | FP16 / BF16 | **495.97** | **500.38** | **518.00** | 4× 141GB / 8× 80GB | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B**（MoE, MLA） | INT4 / Q4 | **353.81** | **355.42** | **361.85** | 2× 192GB / 4× 141GB / 8× 48GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B**（MoE, MLA） | FP8 / INT8 | **706.09** | **707.69** | **714.13** | 4× 192GB / 8× 141GB | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 671B**（MoE, MLA） | FP16 / BF16 | **1,410.64** | **1,412.24** | **1,418.68** | 8× 192GB (B200) | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. アーキテクチャ別の重要ポイント

- **コンテキスト拡張時の VRAM 増加幅が大きく異なる：** 8K から 128K へ拡張すると、Gemma 3 27B は **+58.13 GB**、Llama 3.3 70B は **+37.50 GB** 増える一方、MLA を採用する DeepSeek-R1 は同じ 120K 増でも **+8.04 GB** に抑えられます。
- **単一 GPU での代表的な適合ティア：**
  - **24 GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Gemma 3 27B INT4 8K（**19.26 GB**）。
  - **48 GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Llama 3.3 70B INT4 8K（**40.56 GB**）または Gemma 3 27B FP8 32K（**45.27 GB**）。
  - **80 GB（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Llama 3.3 70B FP8 8K（**77.63 GB**）または INT4 128K（**78.06 GB**）。
  - **141 GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Qwen3-235B-A22B INT4 を 32K まで単一 GPU で稼働可能（**130.25 GB**）。
  - **192 GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** Llama 3.3 70B FP16 128K（**189.26 GB**）または Qwen3-235B-A22B INT4 128K（**147.88 GB**）を単一 GPU で稼働可能。

---

## 3. ご自身のワークロードを確認する

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）により維持・更新されています。*
