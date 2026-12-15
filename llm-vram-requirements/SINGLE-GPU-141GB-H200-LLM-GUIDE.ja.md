# 単一 141GB H200 GPU LLM ガイド：70B–235B VRAM 要件と長コンテキスト容量（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [単一 80GB GPU ガイド](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ja.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）です。単一の **NVIDIA H200 141GB** は **141 GB の HBM3e VRAM** とネイティブ **FP8 Tensor Core** を備えており、マルチ GPU テンソル並列のオーバーヘッドなしで **70B–72B モデルの FP8 128K コンテキスト**、**109B–123B モデルの FP8**、および **Qwen3-235B-A22B の INT4** を **1× GPU** 上で実行できます。

以下の数値はすべて、当社の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）から直接算出しています。

---

## 1. 100 種類のオープンウェイト LLM のうち、1× 141GB H200 に収まるモデル数

| 量子化精度 | 8K コンテキスト（≤ 141 GB） | 32K コンテキスト（≤ 141 GB） | 128K コンテキスト（≤ 141 GB） | 単一 80GB 比（128K） |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **91 / 100** | **91 / 100** | **90 / 100** | +5 モデル |
| **FP8 / INT8（8-bit）** | **89 / 100** | **88 / 100** | **88 / 100** | +13 モデル |
| **FP16 / BF16（16-bit）** | **77 / 100** | **77 / 100** | **77 / 100** | +17 モデル |

---

## 2. 1× 141GB H200 で単一 GPU 実行可能になる代表的な 70B–235B モデル

| モデル | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP8 128K (GB) | 単一 141GB H200 適合サマリー | モデル別 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **40.56** | **48.06** | **77.63** | **85.13** | **115.13** | 1× H200 で FP8 最大 128K に対応 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | **49.17** | **79.84** | **87.34** | **117.34** | 1× H200 で FP8 最大 128K に対応 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **59.73** | **64.22** | **116.95** | **121.45** | **139.45** | 1× H200 で FP8 最大 128K（余裕少）に対応 | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **68.33** | **76.58** | **132.90** | 141.15 | 174.15 | 1× H200 で FP8 8K・INT4 32K に対応（FP8 32K は 1× 192GB B200） | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **76.78** | **82.03** | 150.80 | 156.05 | 177.05 | 1× H200 で INT4 8K・32K に対応（FP8 は 1× 192GB B200） | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | 249.22 | 253.62 | 271.25 | 1× H200 で INT4 8K・32K に対応（FP8 は 2× H200） | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. デプロイ・計算機リンク

- **H200 141GB をレンタル：** [https://cloudgpu.app/ja/rent-h200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*管理：**CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）。*
