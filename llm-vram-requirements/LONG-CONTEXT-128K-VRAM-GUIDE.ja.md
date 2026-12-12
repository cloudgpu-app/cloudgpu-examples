# 128K 長コンテキスト LLM VRAM ガイド：8K→128K 増加量と単一 GPU 選定（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./LONG-CONTEXT-128K-VRAM-GUIDE.md) | [简体中文](./LONG-CONTEXT-128K-VRAM-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。コンテキスト長を **8K から 128K（16 倍のトークン数）** へ拡張すると、GPU 選定の前提が大きく変わります。単一 24 GB GPU では 8K INT4 で **76 / 100** モデルが動作しますが、128K INT4（FP16 KV Cache）では **36 / 100** モデルまで減少します。

以下の件数・VRAM 数値はすべて公開の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式（`合計 VRAM = 重み + KV Cache + 1 GB + 重みの 5%`）です。

---

## 1. 128K コンテキストで単一 GPU に収まるモデル数（100 モデル中、同時実行数 = 1、FP16 KV）

| 単一 GPU 容量帯 | 代表的な GPU | 128K INT4 | 128K INT8 / FP8 | 128K FP16 / BF16 | CloudGPU レンタルページ |
|---|---|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **36 / 100** | 27 / 100 | 17 / 100 | [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **45 / 100** | 39 / 100 | 26 / 100 | [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **61 / 100** | 56 / 100 | 40 / 100 | [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **85 / 100** | 75 / 100 | 60 / 100 | [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **90 / 100** | 88 / 100 | 77 / 100 | [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **91 / 100** | 90 / 100 | 82 / 100 | [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 主要 11 モデルの 8K → 128K VRAM 増加量（INT4 重み、同時実行数 = 1、FP16 KV）

| モデル | 8K 合計 VRAM | 128K 合計 VRAM | 8K → 128K 増加量 | 128K INT4 最小単一 GPU | モデル別 VRAM 内訳 |
|---|---:|---:|---:|---|---|
| **Gemma 3 27B IT** | 19.26 GB | **77.39 GB** | **+58.13 GB** | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 40.56 GB | **78.06 GB** | **+37.50 GB** | 80 GB (A100 / H100) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 20.22 GB | **50.22 GB** | **+30.00 GB** | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | 125.84 GB | **147.88 GB** | **+22.04 GB** | 192 GB (B200) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | 14.85 GB | **33.60 GB** | **+18.75 GB** | 48 GB (L40S) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 10.02 GB | **28.77 GB** | **+18.75 GB** | 32 GB (RTX 5090) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 6.22 GB | **21.22 GB** | **+15.00 GB** | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | 17.76 GB | **29.01 GB** | **+11.25 GB** | 32 GB (RTX 5090) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | 62.88 GB | **71.32 GB** | **+8.44 GB** | 80 GB (A100 / H100) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | 353.81 GB | **361.85 GB** | **+8.04 GB** | マルチ GPU (8× 48GB / 8× 80GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen 2.5 7B Instruct** | 5.43 GB | **11.99 GB** | **+6.56 GB** | 24 GB (RTX 4090) | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |

---

## 3. 128K 長コンテキストに関するよくある質問への直接回答

### 単一 80 GB GPU（A100 80GB / H100）で Llama 3.3 70B の 128K コンテキストは動きますか？
**直接回答：** **INT4・同時実行数 = 1** であれば動作します。FP16 KV Cache 時の合計 VRAM は **78.06 GB**（重み 35.30 GB + KV Cache 40.00 GB + オーバーヘッド 2.76 GB）で、単一 80 GB GPU（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まります。**FP8 KV Cache** を有効にすると KV Cache が半減（20.00 GB）し、合計 **58.06 GB** となって約 22 GB の余裕が生まれます。

### なぜ Gemma 3 27B は 128K で 77.39 GB も必要になるのですか？
**直接回答：** **Gemma 3 27B IT** は `62 層 × 16 KV ヘッド × 128 次元` と、Llama 3.3 70B（`8 KV ヘッド`）の 2 倍の KV ヘッドを持つためです。8K から 128K に伸ばすと FP16 KV Cache が **+58.13 GB** 急増し、合計 VRAM が **19.26 GB**（24 GB 動作可）から **77.39 GB**（**80 GB GPU** 必要）へ跳ね上がります。

### 単一 32 GB RTX 5090 で 128K コンテキストが動く最大級の主要モデルは？
**直接回答：** 主要モデルの中では **Qwen3-30B-A3B（MoE）** が **29.01 GB**、**Qwen3-14B** が **28.77 GB**（いずれも 128K INT4・FP16 KV）で、単一 32 GB RTX 5090 に収まります。

---

## 4. CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
