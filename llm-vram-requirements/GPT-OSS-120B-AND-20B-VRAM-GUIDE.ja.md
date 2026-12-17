# GPT-OSS-120B & GPT-OSS-20B VRAM ガイド：量子化精度・コンテキスト長・GPU 選定（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM ガイド](./MOE-VRAM-GUIDE.ja.md) | [単一 80GB A100 vs H100 ガイド](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**GPT-OSS-120B（116.8B MoE）** と **GPT-OSS-20B（21.0B MoE）** はいずれも Grouped-Query Attention（GQA）を採用しており、KV Cache がコンパクトなため、**128K 長コンテキスト**でも VRAM 増加が緩やかです。

以下の数値はすべて、当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_dataset.csv`、同時実行数 = 1、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）から直接算出しています。

---

## 1. GPT-OSS-120B（116.8B MoE）VRAM 要件

| 量子化精度 | コンテキスト長 | 重み (GB) | KV Cache (GB) | オーバーヘッド (GB) | 推定合計 VRAM (GB) | 推奨 GPU 構成 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 58.40 | 0.56 | 3.92 | **62.88** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4（4-bit）** | 32K | 58.40 | 2.25 | 3.92 | **64.57** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **INT4 / Q4（4-bit）** | 128K | 58.40 | 9.00 | 3.92 | **71.32** | `1× A100 80GB` / `1× H100 80GB` / `4× RTX 3090` |
| **FP8 / INT8（8-bit）** | 8K | 116.80 | 0.56 | 6.84 | **124.20** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8（8-bit）** | 32K | 116.80 | 2.25 | 6.84 | **125.89** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP8 / INT8（8-bit）** | 128K | 116.80 | 9.00 | 6.84 | **132.64** | `1× H200 141GB` / `2× A100 80GB` / `8× RTX 3090` |
| **FP16 / BF16（16-bit）** | 8K | 233.60 | 0.56 | 12.68 | **246.84** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16（16-bit）** | 32K | 233.60 | 2.25 | 12.68 | **248.53** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |
| **FP16 / BF16（16-bit）** | 128K | 233.60 | 9.00 | 12.68 | **255.28** | `4× H100 80GB` / `2× H200 141GB` / `8× RTX 5090` |

- **専用 VRAM ページ：** [https://cloudgpu.app/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. GPT-OSS-20B（21.0B MoE）VRAM 要件

| 量子化精度 | コンテキスト長 | 重み (GB) | KV Cache (GB) | オーバーヘッド (GB) | 推定合計 VRAM (GB) | 推奨 GPU 構成 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 10.50 | 0.38 | 1.52 | **12.40** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4（4-bit）** | 32K | 10.50 | 1.50 | 1.52 | **13.53** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **INT4 / Q4（4-bit）** | 128K | 10.50 | 6.00 | 1.52 | **18.02** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8（8-bit）** | 8K | 21.00 | 0.38 | 2.05 | **23.43** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8（8-bit）** | 32K | 21.00 | 1.50 | 2.05 | **24.55** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP8 / INT8（8-bit）** | 128K | 21.00 | 6.00 | 2.05 | **29.05** | `1× RTX 5090 (32GB)` / `1× L40S 48GB` |
| **FP16 / BF16（16-bit）** | 8K | 42.00 | 0.38 | 3.10 | **45.48** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16（16-bit）** | 32K | 42.00 | 1.50 | 3.10 | **46.60** | `1× L40S 48GB` / `1× RTX 4090 48GB` |
| **FP16 / BF16（16-bit）** | 128K | 42.00 | 6.00 | 3.10 | **51.10** | `1× A100 80GB` / `4× RTX 3090` |

- **専用 VRAM ページ：** [https://cloudgpu.app/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. デプロイおよび計算機リンク

- **RTX 3090 / RTX 4090 / RTX 5090 をレンタル：** [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **L40S / A100 / H100 / H200 をレンタル：** [L40S 48GB](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金（分単位課金・1 分から利用可能・破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ドキュメントは **CloudGPU チーム**（`https://cloudgpu.app`）によりメンテナンスされています。*
