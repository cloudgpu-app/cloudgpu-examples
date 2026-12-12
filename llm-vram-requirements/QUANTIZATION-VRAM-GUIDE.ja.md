# オープンウェイト LLM 量子化 VRAM ガイド：FP16 vs INT8 vs INT4（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./QUANTIZATION-VRAM-GUIDE.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。本ガイドは公開 **100 モデルデータセット**（`open_llm_vram_dataset.csv`）に基づき、重み量子化（**FP16/BF16 16-bit**・**FP8/INT8 8-bit**・**INT4/AWQ/GPTQ/Q4 4-bit**）によって GPU VRAM がどれだけ削減され、24 GB / 48 GB / 80 GB 単一 GPU に収まるモデル数がどう変わるかを整理しています。

---

## 1. なぜ INT4 量子化でも総 VRAM は 75% 減らないのか？

本ガイドの数値はすべて公式 [CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と同一の計算式を使用しています：

$$\text{総 VRAM (GB)} = \underbrace{\frac{\text{パラメータ数} \times \text{ビット幅}}{8}}_{\text{モデル重み}} + \text{KV Cache} + \underbrace{1.0 + 0.05 \times \text{重み}}_{\text{ランタイムオーバーヘッド}}$$

- **モデル重み**はビット幅に比例して縮小します（INT8 = FP16 の 50%、INT4 = FP16 の 25%）。
- **KV Cache**は重みのみの量子化では**変わりません**（モデル構造・コンテキスト長・同時実行数・KV 精度で決まります）。
- **ランタイムオーバーヘッド**（`1.0 GB + 重みの 5%`）は重みとともに減りますが、最低 `1.0 GB` が残ります。

そのため、32K や 128K の長コンテキストでは KV Cache の割合が大きくなり、FP16 から INT4 にしても総 VRAM の削減率は 75% より小さくなります。

---

## 2. 100 モデル中 24 GB / 48 GB / 80 GB 単一 GPU に収まるモデル数（32K コンテキスト、同時実行数 = 1）

| 量子化精度 | ≤ 24 GB ([RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | ≤ 48 GB ([L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | ≤ 80 GB ([A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 35 / 100 | 52 / 100 | 73 / 100 |
| **FP8 / INT8 (8-bit)** | 49 / 100 (+14) | 75 / 100 (+23) | 77 / 100 (+4) |
| **INT4 / AWQ / GPTQ / Q4 (4-bit)** | 61 / 100 (+26 vs FP16) | 77 / 100 (+25 vs FP16) | 89 / 100 (+16 vs FP16) |

---

## 3. 主要 10 モデル FP16 vs INT8 vs INT4 VRAM 比較（32K コンテキスト、同時実行数 = 1）

| モデル | パラメータ数 | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / AWQ / Q4 (GB) | KV Cache (32K) | FP16 → INT4 削減量 | モデル別 VRAM 詳細ページ |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1** | 671.0B | 1,412.24 | 707.69 | 355.42 | 2.14 GB | 1,056.82 GB (74.8%) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B Instruct** | 405.0B | 867.25 | 442.00 | 229.38 | 15.75 GB | 637.87 GB (73.6%) | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 500.38 | 253.62 | 130.25 | 5.88 GB | 370.13 GB (74.0%) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 248.53 | 125.89 | 64.57 | 2.25 GB | 183.96 GB (74.0%) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B Instruct** | 70.6B | 159.26 | 85.13 | 48.06 | 10.00 GB | 111.20 GB (69.8%) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | 32.8B | 77.88 | 43.44 | 26.22 | 8.00 GB | 51.66 GB (66.3%) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Gemma 3 27B IT** | 27.4B | 74.04 | 45.27 | 30.88 | 15.50 GB | 43.16 GB (58.3%) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Mistral Small 3.1 24B** | 24.0B | 56.40 | 31.20 | 18.60 | 5.00 GB | 37.80 GB (67.0%) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Qwen3-14B** | 14.8B | 37.08 | 21.54 | 13.77 | 5.00 GB | 23.31 GB (62.9%) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Llama 3.1 8B Instruct** | 8.03B | 21.86 | 13.43 | 9.22 | 4.00 GB | 12.64 GB (57.8%) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |

---

## 4. 量子化 VRAM に関するよくある質問への直接回答

### Llama 3.3 70B INT4 は単一 48 GB GPU で動かせますか？
**8K コンテキストなら可能（40.56 GB）、32K コンテキストでは 48 GB を 0.06 GB 超過（48.06 GB）します。**
- **8K 内訳：** 重み 35.30 GB + KV Cache 2.50 GB + オーバーヘッド 2.76 GB = **40.56 GB** → 単一 48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) に 7.44 GB の余裕を持って収まります。
- **32K 内訳：** 重み 35.30 GB + KV Cache 10.00 GB + オーバーヘッド 2.76 GB = **48.06 GB** → FP8 KV Cache の有効化、コンテキスト上限の微調整、または単一 80 GB [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) あるいは 2× 48 GB が必要です。

### Qwen3-32B INT4 や Gemma 3 27B INT4 は単一 24 GB RTX 4090 に収まりますか？
**8K コンテキストでは両方収まりますが、32K コンテキストではどちらも 24 GB を超えるため 32 GB RTX 5090 または 48 GB L40S が必要です。**
- **Qwen3-32B INT4：** 8K は **20.22 GB**（単一 24 GB [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) に適合）、32K は **26.22 GB**（32 GB RTX 5090 または 48 GB L40S）。
- **Gemma 3 27B IT INT4：** 8K は **19.26 GB**（単一 24 GB RTX 4090 に適合）、32K は **30.88 GB**（32 GB RTX 5090 または 48 GB L40S）。

### INT4 量子化で単一 80 GB GPU に収まる 100B+ オープンウェイトモデルはどれですか？
**GPT-OSS-120B（116.8B MoE）は INT4 @ 32K で 64.57 GB**（重み 58.40 GB + KV Cache 2.25 GB + オーバーヘッド 3.92 GB）であり、単一 80 GB [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) または [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) に 15.43 GB の余裕を持って収まります。FP16 では **248.53 GB**（マルチ GPU）が必要です。

---

## 5. CloudGPU での GPU 構成と料金体系

CloudGPU は **分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）** です。最新の料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイムの GPU 在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
