# 単一 192GB B200 GPU LLM ガイド：FP16 70B & FP8 123B–141B 長コンテキスト容量（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [単一 141GB H200 ガイド](./SINGLE-GPU-141GB-H200-LLM-GUIDE.ja.md) | [H100 vs H200 vs B200](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）です。単一の **NVIDIA B200 192GB** は **192 GB の HBM3e VRAM** を搭載しており、マルチ GPU テンソル並列なしで **70B–72B モデルのフル FP16/BF16（32K コンテキスト）**、**Mistral Large 123B および Mixtral 8x22B（141B MoE）の FP8（128K コンテキスト）**、および **Qwen3-235B-A22B の INT4（128K コンテキスト）** を **1× GPU** 上で実行できます。

以下の数値はすべて、当社の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）から直接算出しています。

---

## 1. 100 種類のオープンウェイト LLM のうち、1× 192GB B200 に収まるモデル数

| 量子化精度 | 8K コンテキスト（≤ 192 GB） | 32K コンテキスト（≤ 192 GB） | 128K コンテキスト（≤ 192 GB） | 単一 141GB H200 比（32K） |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **92 / 100** | **91 / 100** | **91 / 100** | +0 モデル（8K/128K 各 +1） |
| **FP8 / INT8（8-bit）** | **90 / 100** | **90 / 100** | **90 / 100** | +2 モデル |
| **FP16 / BF16（16-bit）** | **85 / 100** | **85 / 100** | **82 / 100** | +8 モデル |

---

## 2. 1× 192GB B200 で単一 GPU 実行可能になる代表的な 70B–235B モデル

| モデル | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 8K (GB) | FP16 32K (GB) | 単一 192GB B200 適合サマリー | モデル別 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | **78.06** | **85.13** | **115.13** | **151.76** | **159.26** | 1× B200 でフル FP16 最大 32K および FP8 128K に対応 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **79.17** | **87.34** | **117.34** | **156.17** | **163.67** | 1× B200 でフル FP16 最大 32K および FP8 128K に対応 | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Scout (17B×16E MoE)** | **82.22** | **121.45** | **139.45** | 231.40 | 235.90 | 1× B200 で FP8 128K に対応（約 52 GB の余裕） | [llama-4-scout](https://cloudgpu.app/vram/llama-4-scout?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mistral Large 123B (2411)** | **109.58** | **141.15** | **174.15** | 262.05 | 270.30 | 1× B200 で FP8 最大 128K に対応 | [mistral-large-123b](https://cloudgpu.app/vram/mistral-large-123b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Mixtral 8x22B (141B MoE)** | **103.03** | **156.05** | **177.05** | 298.85 | 304.10 | 1× B200 で FP8 最大 128K に対応 | [mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **147.88** | 253.62 | 271.25 | 495.97 | 500.38 | 1× B200 で INT4 最大 128K に対応（FP8 は 2× B200） | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. デプロイ・計算機リンク

- **B200 192GB をレンタル：** [https://cloudgpu.app/ja/rent-b200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*管理：**CloudGPU チーム**（`https://cloudgpu.app/ja/rent-gpu`）。*
