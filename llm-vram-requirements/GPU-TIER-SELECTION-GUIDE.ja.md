# 単一 GPU VRAM 容量別選定ガイド：24 GB / 32 GB / 48 GB / 80 GB / 141 GB / 192 GB（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./GPU-TIER-SELECTION-GUIDE.md) | [简体中文](./GPU-TIER-SELECTION-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。単一 GPU の VRAM 容量帯を適切に選ぶことで、マルチ GPU テンソル並列を使わずに動かせるオープンウェイト LLM の範囲と KV Cache 用のコンテキスト余裕が決まります。

以下のモデル件数・VRAM 数値はすべて公開の **100 モデル オープンウェイト LLM VRAM データセット**（`open_llm_vram_dataset.csv`）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式（`合計 VRAM = 重み + KV Cache + 1 GB + 重みの 5%`）です。

---

## 1. 各単一 GPU 容量帯で動作するオープンウェイト LLM 件数（100 モデル中、同時実行数 = 1、FP16 KV）

| 単一 GPU 容量帯 | 代表的な GPU | 8K INT4 | 8K INT8/FP8 | 8K FP16 | 32K INT4 | 32K INT8/FP8 | 32K FP16 | CloudGPU レンタルページ |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB** | RTX 4090 / RTX 3090 | **76 / 100** | 54 / 100 | 38 / 100 | **61 / 100** | 49 / 100 | 35 / 100 | [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB** | RTX 5090 | **77 / 100** | 59 / 100 | 42 / 100 | **76 / 100** | 58 / 100 | 38 / 100 | [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB** | L40S / RTX 4090 48GB | **85 / 100** | 76 / 100 | 54 / 100 | **77 / 100** | 75 / 100 | 52 / 100 | [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB** | A100 80GB / H100 | **90 / 100** | 83 / 100 | 75 / 100 | **89 / 100** | 77 / 100 | 73 / 100 | [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB** | H200 | **91 / 100** | 89 / 100 | 77 / 100 | **91 / 100** | 88 / 100 | 77 / 100 | [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB** | B200 | **92 / 100** | 90 / 100 | 85 / 100 | **91 / 100** | 90 / 100 | 85 / 100 | [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 主要 9 モデルの 32K コンテキスト単一 GPU 選定表（同時実行数 = 1）

| モデル | INT4 合計 VRAM | INT4 最小単一 GPU | INT8/FP8 合計 VRAM | INT8/FP8 最小単一 GPU | FP16/BF16 合計 VRAM | FP16 最小単一 GPU | モデル別 VRAM 内訳 |
|---|---:|---|---:|---|---:|---|---|
| **Llama 3.1 8B Instruct** | 9.22 GB | 24 GB (RTX 4090) | 13.43 GB | 24 GB (RTX 4090) | 21.86 GB | 24 GB (RTX 4090) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Mistral Small 3.1 24B** | 18.60 GB | 24 GB (RTX 4090) | 31.20 GB | 32 GB (RTX 5090) | 56.40 GB | 80 GB (A100 / H100) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-30B-A3B (MoE)** | 20.01 GB | 24 GB (RTX 4090) | 36.02 GB | 48 GB (L40S) | 68.05 GB | 80 GB (A100 / H100) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-32B** | 26.22 GB | 32 GB (RTX 5090) | 43.44 GB | 48 GB (L40S) | 77.88 GB | 80 GB (A100 / H100) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 30.88 GB | 32 GB (RTX 5090) | 45.27 GB | 48 GB (L40S) | 74.04 GB | 80 GB (A100 / H100) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | 48.06 GB | 80 GB (A100 / H100)* | 85.13 GB | 141 GB (H200) | 159.26 GB | 192 GB (B200) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B-Instruct** | 49.17 GB | 80 GB (A100 / H100)* | 87.34 GB | 141 GB (H200) | 163.67 GB | 192 GB (B200) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |
| **GPT-OSS-120B (MoE)** | 64.57 GB | 80 GB (A100 / H100) | 125.89 GB | 141 GB (H200) | 248.53 GB | マルチ GPU | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Qwen3-235B-A22B (MoE)** | 130.25 GB | 141 GB (H200) | 253.62 GB | マルチ GPU | 500.38 GB | マルチ GPU | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |

*\*8K コンテキスト（INT4、同時実行数 = 1）では、Llama 3.3 70B（40.56 GB）と Qwen2.5-72B（41.67 GB）はいずれも単一 48 GB GPU（L40S / RTX 4090 48GB 等）に収まります。*

---

## 3. 単一 GPU 選定に関するよくある質問への直接回答

### 24 GB（RTX 4090）から 32 GB（RTX 5090）に上げると何が動くようになりますか？
**直接回答：** **8K INT4** では差はわずかですが（76 vs 77 / 100）、**32K INT4** では **32 GB が 15 モデル多く収容できます**（**76 / 100** vs **61 / 100**）。特に **Qwen3-32B**（26.22 GB）や **Gemma 3 27B IT**（30.88 GB）をコンテキスト削減なしで単一 GPU 動作でき、**Mistral Small 3.1 24B の 32K FP8/INT8（31.20 GB）** も 1 枚で動作します。

### 48 GB（L40S）と 80 GB（A100 / H100）はどう使い分けるべきですか？
**直接回答：**
- **48 GB：** **24B〜32B モデルの 32K INT8/FP8**（75 / 100 モデル対応：Qwen3-32B 43.44 GB、Gemma 3 27B IT 45.27 GB 等）や、**70B〜72B モデルの 8K INT4**（Llama 3.3 70B = 40.56 GB）に適しています。
- **80 GB：** **70B〜72B モデルの 32K〜128K INT4**（Llama 3.3 70B は 32K で 48.06 GB のため並列余裕あり）、**120B MoE の INT4**（GPT-OSS-120B = 64.57 GB）、または **24B〜32B モデルのフル精度 FP16/BF16**（73 / 100 モデル対応）に適しています。

### マルチ GPU なしで 70B FP8/FP16 や 235B MoE を 1 枚で動かせる GPU は？
**直接回答：**
- **141 GB（H200）：** **Llama 3.3 70B**（85.13 GB）、**Qwen2.5-72B**（87.34 GB）、**GPT-OSS-120B**（125.89 GB）の **32K FP8/INT8** に加え、**Qwen3-235B-A22B の 32K INT4（130.25 GB）** を単一カードで実行できます。
- **192 GB（B200）：** **Llama 3.3 70B（159.26 GB）** と **Qwen2.5-72B（163.67 GB）** のフル精度 **32K FP16/BF16**、さらに **GLM-4.5 355B MoE の 8K INT4（190.25 GB）** を単一カードで実行できます。

---

## 4. CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください：

- [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [GPU レンタル一覧](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
