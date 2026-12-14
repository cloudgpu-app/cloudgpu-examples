# 同時実行数・バッチサイズ別 オープンウェイト LLM VRAM スケーリングガイド（2026）

[← 日本語 README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV ガイド](./KV-CACHE-VRAM-GUIDE.ja.md) | [OOM 対策ガイド](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。推論の同時実行数が増えてもモデル重みの VRAM は一定ですが、**KV Cache の VRAM は `同時実行数 × コンテキスト長` に比例して増加**します。32K コンテキストで同時実行数を 1 から **4（concurrency = 4）** に引き上げると、**FP8 KV Cache**（`--kv-cache-dtype fp8`）を有効にしない限り、多くの主要モデルが単一 GPU の VRAM 上限を超えます。

以下の数値はすべて、当社の **100 モデル単一実行データセット**（`open_llm_vram_dataset.csv`）および **1,200 行の同時実行数 4 FP16/FP8 KV データセット**（`open_llm_vram_concurrency_fp8kv.csv`）から、再現可能な計算式 `合計 VRAM = モデル重み + (単一 KV Cache × 同時実行数) + 1.0 GB + 5% × モデル重み` により算出しています。

---

## 1. 同時実行数 1 vs 4 の VRAM 比較（FP8 重み・32K コンテキスト）

| モデル | c=1 合計 VRAM (GB) | c=4 FP16 KV (GB) | c=4 FP8 KV (GB) | FP8 KV 削減量 | c=4 FP8 KV で収まる GPU 構成 | 専用 VRAM ページ |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 13.43 | 25.43 (KV: 16.0) | **17.43** (KV: 8.0) | **8.00 GB** | **1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | 21.54 | 36.54 (KV: 20.0) | **26.54** (KV: 10.0) | **10.00 GB** | **1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | 45.27 | 91.77 (KV: 62.0) | **60.77** (KV: 31.0) | **31.00 GB** | **1× 80GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | 43.44 | 67.44 (KV: 32.0) | **51.44** (KV: 16.0) | **16.00 GB** | **1× 80GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | 85.13 | 115.13 (KV: 40.0) | **95.13** (KV: 20.0) | **20.00 GB** | **1× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B** | 253.62 | 271.25 (KV: 23.5) | **259.50** (KV: 11.75) | **11.75 GB** | **2× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）/ 2× 192GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MLA)** | 707.69 | 714.13 (KV: 8.58) | **709.84** (KV: 4.29) | **4.29 GB** | **8× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）/ 4× 192GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 本番同時実行におけるアーキテクチャ上のポイント

- **FP8 KV Cache で同時実行時の KV 負荷を半減：** `concurrency=4, 32K` の条件で FP8 KV Cache を有効にすると、**Llama 3.1 8B**・**Qwen3-14B**・**Gemma 3 27B** はそれぞれ単一 **24 GB**・**32 GB**・**80 GB** GPU に収まり、上位 GPU への移行を回避できます。
- **128K 長コンテキストにおける MLA と GQA の差（4 同時実行・FP8 重み）：** **DeepSeek-R1** は MLA（Multi-head Latent Attention）を採用しており、4 同時実行 128K でも FP16 KV Cache はわずか **34.31 GB**（FP8 KV は `17.16 GB`）です。一方、GQA の密モデルでは **Llama 3.3 70B** が **160.0 GB** FP16 KV（FP8 KV は `80.0 GB`）、**Gemma 3 27B** が **248.0 GB** FP16 KV（FP8 KV は `124.0 GB`）を必要とします。

---

## 3. 任意の同時実行数を計算してデプロイ

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）が管理しています。*
