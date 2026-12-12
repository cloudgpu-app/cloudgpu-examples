# KV Cache VRAM 計算と FP8 KV 削減ガイド：GQA vs MLA 比較（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./KV-CACHE-VRAM-GUIDE.md) | [简体中文](./KV-CACHE-VRAM-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。オープンウェイト LLM を長コンテキスト（32K〜128K）や複数同時実行で運用する場合、モデル重みよりも **KV Cache** が先に GPU VRAM のボトルネックになることが多くあります。

以下の数値はすべて公開の **100 モデル オープンウェイトデータセット**（`open_llm_vram_concurrency_fp8kv.csv` および `model_architecture_index.csv`）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と Hugging Face 公式 `config.json` に完全に準拠しています。

---

## 1. KV Cache の計算式（GQA vs MLA）

当データセットの 100 モデル構成一覧（`model_architecture_index.csv`）では、**93 モデルが GQA（Grouped-Query Attention）**、**7 モデルが MLA（Multi-head Latent Attention）**（DeepSeek-R1、DeepSeek-R1-0528、DeepSeek-V3、DeepSeek-V3.1、Kimi K2、DeepSeek-V2-Lite、DeepSeek-Coder-V2-Lite）を採用しています。

- **GQA：**
  `KV Cache (バイト) = 2 × 層数 × KV ヘッド数 × ヘッド次元 × コンテキスト長 × 同時実行数 × 1要素あたりのバイト数`
- **MLA：**
  `KV Cache (バイト) = 層数 × (kv_lora_rank + qk_rope_head_dim) × コンテキスト長 × 同時実行数 × 1要素あたりのバイト数`
- **KV Cache 精度（1要素あたりのバイト数）：**
  - `FP16 / BF16 KV`：**2 バイト**
  - `FP8 KV`（vLLM / SGLang の `--kv-cache-dtype fp8`）：**1 バイト** — KV Cache VRAM を **50% 削減**

合計 VRAM 計算式：`合計 VRAM = モデル重み + KV Cache + オーバーヘッド（1 GB + 重みの 5%）`

---

## 2. 主要 10 モデルの FP16 KV vs FP8 KV 比較（INT4 重み、同時実行数 = 4）

| モデル | KV 方式 | コンテキスト | 重み (GB) | FP16 KV (GB) | FP8 KV (GB) | FP8 削減 (GB) | 合計 (FP16 KV) | 合計 (FP8 KV) | モデル別 VRAM 内訳 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gemma 3 27B IT** | GQA (62層, 16 KVH) | 32K | 13.70 | 62.00 | 31.00 | **31.00** | 77.39 GB | **46.39 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Gemma 3 27B IT** | GQA (62層, 16 KVH) | 128K | 13.70 | 248.00 | 124.00 | **124.00** | 263.38 GB | **139.38 GB** | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Llama 3.3 70B Instruct** | GQA (80層, 8 KVH) | 32K | 35.30 | 40.00 | 20.00 | **20.00** | 78.06 GB | **58.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B Instruct** | GQA (80層, 8 KVH) | 128K | 35.30 | 160.00 | 80.00 | **80.00** | 198.06 GB | **118.06 GB** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | GQA (64層, 8 KVH) | 32K | 16.40 | 32.00 | 16.00 | **16.00** | 50.22 GB | **34.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | GQA (64層, 8 KVH) | 128K | 16.40 | 128.00 | 64.00 | **64.00** | 146.22 GB | **82.22 GB** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94層, 4 KVH) | 32K | 117.50 | 23.50 | 11.75 | **11.75** | 147.88 GB | **136.12 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | GQA (94層, 4 KVH) | 128K | 117.50 | 94.00 | 47.00 | **47.00** | 218.38 GB | **171.38 GB** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mistral Small 3.1 24B** | GQA (40層, 8 KVH) | 32K | 12.00 | 20.00 | 10.00 | **10.00** | 33.60 GB | **23.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Mistral Small 3.1 24B** | GQA (40層, 8 KVH) | 128K | 12.00 | 80.00 | 40.00 | **40.00** | 93.60 GB | **53.60 GB** | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Llama 3.1 8B Instruct** | GQA (32層, 8 KVH) | 32K | 4.01 | 16.00 | 8.00 | **8.00** | 21.22 GB | **13.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B Instruct** | GQA (32層, 8 KVH) | 128K | 4.01 | 64.00 | 32.00 | **32.00** | 69.22 GB | **37.22 GB** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48層, 4 KVH) | 32K | 15.25 | 12.00 | 6.00 | **6.00** | 29.01 GB | **23.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Qwen3-30B-A3B (MoE)** | GQA (48層, 4 KVH) | 128K | 15.25 | 48.00 | 24.00 | **24.00** | 65.01 GB | **41.01 GB** | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **GPT-OSS-120B (MoE)** | GQA (36層, 8 KVH, hd=64) | 32K | 58.40 | 9.00 | 4.50 | **4.50** | 71.32 GB | **66.82 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | GQA (36層, 8 KVH, hd=64) | 128K | 58.40 | 36.00 | 18.00 | **18.00** | 98.32 GB | **80.32 GB** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1 (671B MoE)** | MLA (61層, 512+64) | 32K | 335.50 | 8.58 | 4.29 | **4.29** | 361.85 GB | **357.56 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | MLA (61層, 512+64) | 128K | 335.50 | 34.31 | 17.16 | **17.15** | 387.59 GB | **370.43 GB** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Kimi K2 (1T MoE)** | MLA (61層, 512+64) | 128K | 500.00 | 34.31 | 17.16 | **17.15** | 560.31 GB | **543.16 GB** | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |

---

## 3. KV Cache に関するよくある質問への直接回答

### なぜ 671B の DeepSeek-R1 は 70B の Llama 3.3 より KV Cache が小さいのですか？
**直接回答：** DeepSeek-R1 は **MLA（Multi-head Latent Attention）** により KV Cache を低ランク潜在ベクトル（`kv_lora_rank = 512`、`qk_rope_head_dim = 64`、全 61 層）に圧縮しています。**128K コンテキスト・同時実行数 = 4** でも FP16 KV Cache はわずか **34.31 GB**（FP8 KV は **17.16 GB**）です。一方、Llama 3.3 70B は **GQA**（`80 層 × 8 KV ヘッド × 128 次元`）のため、同条件で FP16 KV Cache が **160.00 GB**（FP8 KV は **80.00 GB**）と約 **4.7 倍** になります。

### FP8 KV Cache を有効にすると 1 段階小さい GPU に収まる例は？
**直接回答：**
- **Mistral Small 3.1 24B（INT4、32K、同時実行数 = 4）：** **33.60 GB** → **23.60 GB** に削減され、単一 **24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まります。
- **Qwen3-30B-A3B（INT4、32K、同時実行数 = 4）：** **29.01 GB** → **23.01 GB** に削減され、単一 **24 GB GPU** に収まります。
- **Gemma 3 27B IT（INT4、32K、同時実行数 = 4）：** **77.39 GB**（80 GB 必要）→ **46.39 GB** に削減され、単一 **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まります。
- **Llama 3.3 70B（INT4、128K、同時実行数 = 4）：** **198.06 GB** → **118.06 GB** に削減され、単一 **141 GB H200** に収まります。

### 全 100 モデルの FP8 KV 削減量をローカルで確認する方法は？
**直接回答：** 同梱スクリプト `query_examples.py` を実行してください：
```bash
python3 query_examples.py --model gemma-3-27b --max-context
```
または [CloudGPU GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) で精度・コンテキスト長・同時実行数をリアルタイムに試算できます。

---

## 4. CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
