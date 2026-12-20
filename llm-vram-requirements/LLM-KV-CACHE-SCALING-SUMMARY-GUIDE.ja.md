# オープンウェイト LLM KV Cache VRAM スケーリング概要ガイド（GQA vs MLA、8K〜128K コンテキスト）

私たちは **CloudGPU チーム**です。本ガイドは公開データセット（`open_llm_vram_dataset.csv` および `open_llm_vram_kv_cache_scaling_summary.csv`、v2.32.2、2026-12-20 更新）に基づき、**100 種類のオープンウェイト LLM**（GQA 93 モデル、MLA 7 モデル）における **FP16/BF16・FP8/INT8・INT4/Q4** 量子化での **FP16 KV Cache の 8K → 32K → 128K スケーリング**をまとめたリファレンスです。

- **構造化データ**：[open_llm_vram_kv_cache_scaling_summary.csv](./open_llm_vram_kv_cache_scaling_summary.csv) | [open_llm_vram_kv_cache_scaling_summary.jsonl](./open_llm_vram_kv_cache_scaling_summary.jsonl)
- **オンライン計算機**：[CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator)
- **最新料金・デプロイ**：[CloudGPU 料金ページ](https://cloudgpu.app/ja/pricing) | [デプロイ画面](https://cloudgpu.app/ja/deploy)（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。1 回の入金で $100 以上なら $10 ボーナス、$500 以上なら $60 ボーナス、上位条件のみ適用）

---

## 主な結論（要点）

1. **128K コンテキスト + INT4/Q4 では、100 モデル中 76 モデルで KV Cache がモデル重みを超過します。**
   - 全 100 モデル（同時実行数 = 1、FP16 KV Cache）で、KV Cache 中央値は 8K の **1.25 GB** → 32K の **5.00 GB** → 128K の **20.00 GB** へと **16 倍**に増加します。
   - INT4/Q4 における総 VRAM に占める KV Cache 比率の中央値は、8K の **9.8%** から 32K で **30.3%**、128K で **63.5%**（最大 **94.1%**）に達します。
2. **128K コンテキストにおける GQA（93 モデル）vs MLA（7 モデル）：**
   - **GQA（93 モデル）**：KV Cache 中央値は **20.00 GB**（範囲 **1.50 GB – 100.00 GB**）。KV Cache が重みを超えるモデル数は INT4/Q4 で **76 / 93（81.7%）**、FP8/INT8 で **45 / 93**、FP16/BF16 で **25 / 93** です。
   - **MLA（7 モデル）**：KV Cache 中央値は **8.58 GB**（範囲 **3.80 GB – 8.58 GB**）。INT4/Q4 + 128K でも総 VRAM 比率の中央値はわずか **2.4%**（最大 **29.1%**）で、KV Cache が重みを超えるモデルは **0 / 7** です。
3. **重みの量子化だけでは長コンテキスト OOM を防げない理由：**
   - 重みを FP16 から INT4 に量子化すると重み VRAM は約 1/4 になりますが、**FP16 KV Cache は変わりません**（128K 中央値 **20.00 GB**）。長コンテキストや高並列運用では FP8 KV Cache やマルチ GPU 構成を検討してください。

---

## 全 100 モデル集計表（同時実行数 = 1、FP16 KV Cache）

| 量子化精度 | コンテキスト長 | モデル数 | 最小 KV (GB) | 中央値 KV (GB) | 最大 KV (GB) | KV 比率中央値 | KV 比率最大値 | KV > 重みモデル数 | 総 VRAM 中央値 (GB) | 最頻推奨 GPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| FP16 / BF16 (16-bit) | 8,192 | 100 | 0.09 | 1.25 | 6.25 | 2.8% | 28.0% | 0 | 34.66 | RTX 3090 |
| FP16 / BF16 (16-bit) | 32,768 | 100 | 0.38 | 5.00 | 25.00 | 10.3% | 60.8% | 5 | 38.37 | RTX 3090 |
| FP16 / BF16 (16-bit) | 131,072 | 100 | 1.50 | 20.00 | 100.00 | 31.4% | 86.1% | 25 | 64.56 | 2x RTX 3090 |
| FP8 / INT8 (8-bit) | 8,192 | 100 | 0.09 | 1.25 | 6.25 | 5.3% | 37.5% | 1 | 18.20 | RTX 3090 |
| FP8 / INT8 (8-bit) | 32,768 | 100 | 0.38 | 5.00 | 25.00 | 18.4% | 70.6% | 11 | 24.61 | RTX 3090 |
| FP8 / INT8 (8-bit) | 131,072 | 100 | 1.50 | 20.00 | 100.00 | 47.4% | 90.6% | 45 | 45.02 | 2x RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 8,192 | 100 | 0.09 | 1.25 | 6.25 | 9.8% | 50.0% | 5 | 10.34 | RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 100 | 0.38 | 5.00 | 25.00 | 30.3% | 80.0% | 25 | 16.89 | RTX 3090 |
| INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 100 | 1.50 | 20.00 | 100.00 | 63.5% | 94.1% | 76 | 33.60 | RTX 3090 |

---

## GQA vs MLA 比較（INT4/Q4・FP16/BF16）

| アテンション方式 | 量子化精度 | コンテキスト長 | モデル数 | 最小 KV (GB) | 中央値 KV (GB) | 最大 KV (GB) | KV 比率中央値 | KV > 重みモデル数 | 総 VRAM 中央値 (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GQA** | FP16 / BF16 (16-bit) | 8,192 | 93 | 0.09 | 1.25 | 6.25 | 2.8% | 0 | 33.52 |
| **GQA** | FP16 / BF16 (16-bit) | 32,768 | 93 | 0.38 | 5.00 | 25.00 | 10.4% | 5 | 38.08 |
| **GQA** | FP16 / BF16 (16-bit) | 131,072 | 93 | 1.50 | 20.00 | 100.00 | 31.8% | 25 | 56.98 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 8,192 | 93 | 0.09 | 1.25 | 6.25 | 9.9% | 5 | 10.27 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 93 | 0.38 | 5.00 | 25.00 | 30.5% | 25 | 15.00 |
| **GQA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 93 | 1.50 | 20.00 | 100.00 | 63.7% | 76 | 33.33 |
| **MLA** | FP16 / BF16 (16-bit) | 8,192 | 7 | 0.24 | 0.54 | 0.54 | 0.0% | 0 | 1,410.64 |
| **MLA** | FP16 / BF16 (16-bit) | 32,768 | 7 | 0.95 | 2.14 | 2.14 | 0.2% | 0 | 1,412.24 |
| **MLA** | FP16 / BF16 (16-bit) | 131,072 | 7 | 3.80 | 8.58 | 8.58 | 0.6% | 0 | 1,418.68 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 8,192 | 7 | 0.24 | 0.54 | 0.54 | 0.2% | 0 | 353.81 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 32,768 | 7 | 0.95 | 2.14 | 2.14 | 0.6% | 0 | 355.42 |
| **MLA** | INT4 / AWQ / GPTQ / Q4 (4-bit) | 131,072 | 7 | 3.80 | 8.58 | 8.58 | 2.4% | 0 | 361.85 |

---

## 計算式

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

任意のコンテキスト長・FP8 KV Cache・同時実行数の試算には [CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator) または [open_llm_vram_concurrency_fp8kv.csv](./open_llm_vram_concurrency_fp8kv.csv) をご利用ください。最新料金と在庫は [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing) および [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy) をご確認ください。
