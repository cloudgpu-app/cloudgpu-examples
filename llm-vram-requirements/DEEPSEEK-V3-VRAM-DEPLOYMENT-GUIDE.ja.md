# DeepSeek-V3 & DeepSeek-V3.1（671B MoE）+ V2-Lite VRAM ガイド：MLA とクラスター構成（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [DeepSeek-R1 全ファミリーガイド](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ja.md) | [8× H100 vs H200 vs B200 クラスターガイド](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**DeepSeek-V3** と **DeepSeek-V3.1**（総パラメータ数 `671B` MoE）はいずれも Multi-head Latent Attention（MLA）を採用しており、同時実行数 1 の KV Cache は 8K でわずか **0.54 GB**、128K でも **8.58 GB** に抑えられます。そのため、INT4 は **8× RTX 4090 48GB（384 GB）**（`353.81〜361.85 GB`）、ネイティブ FP8 は **8× H200（1,128 GB）**（`706.09〜714.13 GB`）、FP16/BF16 は **8× B200（1,536 GB）**（`1,410.64〜1,418.68 GB`）で動作します。

以下の数値はすべて、当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_dataset.csv`、同時実行数 = 1、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）から直接算出しています。

---

## 1. DeepSeek-V3 & DeepSeek-V3.1（671B MoE・MLA）VRAM 要件

| 量子化精度 | コンテキスト長 | 重み (GB) | KV Cache (GB) | オーバーヘッド (GB) | 推定合計 VRAM (GB) | 推奨 GPU 構成 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K | 335.50 | 0.54 | 17.78 | **353.81** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 32K | 335.50 | 2.14 | 17.78 | **355.42** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **INT4 / Q4（4-bit）** | 128K | 335.50 | 8.58 | 17.78 | **361.85** | `8× RTX 4090 48GB` / `8× A100 80GB` / `4× H200 141GB` |
| **FP8 / INT8（8-bit）** | 8K | 671.00 | 0.54 | 34.55 | **706.09** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8（8-bit）** | 32K | 671.00 | 2.14 | 34.55 | **707.69** | `8× H200 141GB` / `4× B200 192GB` |
| **FP8 / INT8（8-bit）** | 128K | 671.00 | 8.58 | 34.55 | **714.13** | `8× H200 141GB` / `4× B200 192GB` |
| **FP16 / BF16（16-bit）** | 8K | 1,342.00 | 0.54 | 68.10 | **1,410.64** | `8× B200 192GB` |
| **FP16 / BF16（16-bit）** | 32K | 1,342.00 | 2.14 | 68.10 | **1,412.24** | `8× B200 192GB` |
| **FP16 / BF16（16-bit）** | 128K | 1,342.00 | 8.58 | 68.10 | **1,418.68** | `8× B200 192GB` |

- **専用 VRAM ページ：** [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [deepseek-v3-1](https://cloudgpu.app/vram/deepseek-v3-1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 2. DeepSeek-V2-Lite（15.7B MoE・MLA）単一 GPU VRAM 要件

| 量子化精度 | コンテキスト長 | 重み (GB) | KV Cache (GB) | オーバーヘッド (GB) | 推定合計 VRAM (GB) | 推奨 GPU 構成 |
|---|---|---:|---:|---:|---:|---|
| **INT4 / Q4（4-bit）** | 8K / 32K / 128K | 7.85 | 0.24 / 0.95 / 3.80 | 1.39 | **9.48 / 10.19 / 13.04** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP8 / INT8（8-bit）** | 8K / 32K / 128K | 15.70 | 0.24 / 0.95 / 3.80 | 1.79 | **17.72 / 18.43 / 21.28** | `1× RTX 3090 (24GB)` / `1× RTX 4090 (24GB)` |
| **FP16 / BF16（16-bit）** | 8K / 32K / 128K | 31.40 | 0.24 / 0.95 / 3.80 | 2.57 | **34.21 / 34.92 / 37.77** | `1× L40S 48GB` / `1× RTX 4090 48GB` |

- **専用 VRAM ページ：** [deepseek-v2-lite](https://cloudgpu.app/vram/deepseek-v2-lite?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 3. デプロイおよび計算機リンク

- **H200 / B200 / A100 クラスターをレンタル：** [H200 141GB](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **RTX 4090 48GB / L40S / RTX 3090 をレンタル：** [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金（分単位課金・1 分から利用可能・破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ドキュメントは **CloudGPU チーム**（`https://cloudgpu.app`）によりメンテナンスされています。*
