# GLM-4.5（355B MoE）& Kimi K2（1T MoE）VRAM ガイド：量子化精度・コンテキスト長・クラスター構成（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM ガイド](./MOE-VRAM-GUIDE.ja.md) | [8× H100 vs H200 vs B200 クラスターガイド](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**GLM-4.5（355B MoE・GQA）** と **Kimi K2（1T MoE・MLA）** は、メモリ特性が大きく異なる最先端のオープンウェイト MoE モデルです。**GLM-4.5** は INT4・128K で **8× RTX 5090（256 GB）** に収まり（`233.38 GB`）、FP8・128K では **8× A100/H100（640 GB）** に対応します（`419.75 GB`）。一方、**Kimi K2** は Multi-head Latent Attention（MLA）を採用しているため、128K コンテキストでも KV Cache がわずか **8.58 GB** に抑えられ、INT4 は **8× A100/H100（640 GB）**（`534.58 GB`）、FP8 は **8× H200（1,128 GB）**（`1,059.58 GB`）で動作します。

以下の数値はすべて、当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_dataset.csv`、同時実行数 = 1、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）から直接算出しています。

---

## 1. GLM-4.5（355B MoE）VRAM 要件

| 量子化精度 | コンテキスト長 | 重み (GB) | KV Cache (GB) | オーバーヘッド (GB) | 推定合計 VRAM (GB) | 推奨 GPU 構成 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 177.50 | 2.88 | 9.88 | **190.25** | `1× B200 192GB` / `8× RTX 3090` / `4× A100 80GB` |
| **INT4 / Q4（4-bit）** | 32K | 177.50 | 11.50 | 9.88 | **198.88** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **INT4 / Q4（4-bit）** | 128K | 177.50 | 46.00 | 9.88 | **233.38** | `8× RTX 5090` / `4× A100 80GB` / `2× H200 141GB` |
| **FP8 / INT8（8-bit）** | 8K | 355.00 | 2.88 | 18.75 | **376.62** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 32K | 355.00 | 11.50 | 18.75 | **385.25** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 128K | 355.00 | 46.00 | 18.75 | **419.75** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP16 / BF16（16-bit）** | 8K | 710.00 | 2.88 | 36.50 | **749.38** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16（16-bit）** | 32K | 710.00 | 11.50 | 36.50 | **758.00** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16（16-bit）** | 128K | 710.00 | 46.00 | 36.50 | **792.50** | `8× H200 141GB` / `8× B200 192GB` |

- **専用 VRAM ページ：** [https://cloudgpu.app/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. Kimi K2（1T MoE・MLA）VRAM 要件

| 量子化精度 | コンテキスト長 | 重み (GB) | KV Cache (GB) | オーバーヘッド (GB) | 推定合計 VRAM (GB) | 推奨 GPU 構成 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 500.00 | 0.54 | 26.00 | **526.54** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 32K | 500.00 | 2.14 | 26.00 | **528.14** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 128K | 500.00 | 8.58 | 26.00 | **534.58** | `8× A100 80GB` / `8× H100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 8K | 1,000.00 | 0.54 | 51.00 | **1,051.54** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8（8-bit）** | 32K | 1,000.00 | 2.14 | 51.00 | **1,053.14** | `8× H200 141GB` / `8× B200 192GB` |
| **FP8 / INT8（8-bit）** | 128K | 1,000.00 | 8.58 | 51.00 | **1,059.58** | `8× H200 141GB` / `8× B200 192GB` |
| **FP16 / BF16（16-bit）** | 8K | 2,000.00 | 0.54 | 101.00 | **2,101.54** | マルチノード（`2× 8× H200` / `2× 8× B200`） |
| **FP16 / BF16（16-bit）** | 32K | 2,000.00 | 2.14 | 101.00 | **2,103.14** | マルチノード（`2× 8× H200` / `2× 8× B200`） |
| **FP16 / BF16（16-bit）** | 128K | 2,000.00 | 8.58 | 101.00 | **2,109.58** | マルチノード（`2× 8× H200` / `2× 8× B200`） |

- **専用 VRAM ページ：** [https://cloudgpu.app/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. デプロイおよび計算機リンク

- **A100 / H100 / H200 / B200 クラスターをレンタル：** [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **マルチ GPU RTX 4090 48GB / RTX 5090 をレンタル：** [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金（分単位課金・1 分から利用可能・破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ドキュメントは **CloudGPU チーム**（`https://cloudgpu.app`）によりメンテナンスされています。*
