# 単一 GPU VRAM ティア別カバレッジ概要：24 GB 〜 192 GB（100 オープンウェイト LLM、2026）

[← データセット日本語 README へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [コンテキスト長別 VRAM 増加（8K→128K）](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ja.md) | [English Version](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。単一の **24 GB・32 GB・48 GB・80 GB・141 GB・192 GB GPU** で何種類のオープンウェイト LLM を動かせるのか、また各ティアの最大対応パラメータ規模はどれくらいでしょうか？当チームの **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から、9 行の派生カバレッジ集計テーブル（[`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_gpu_tier_coverage_summary.jsonl)）を生成し、**8K・32K・128K** コンテキスト長 × **FP16・FP8・INT4** 精度（`concurrency=1`、FP16 KV Cache、統一式：`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）をまとめました。

---

## 1. 6 つの単一 GPU ティア別モデルカバレッジ（100 モデル、同時実行数 = 1）

| コンテキスト | 精度 | 24 GB ([4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 38 (最大 10.3B) | 42 (最大 14.0B) | 54 (最大 21.0B) | 75 (最大 34.8B) | 77 (最大 46.7B) | 85 (最大 78.0B) |
| **8K** | **FP8** | 54 (最大 21.0B) | 59 (最大 24.0B) | 76 (最大 41.9B) | 83 (最大 72.7B) | 89 (最大 123.0B) | 90 (最大 141.0B) |
| **8K** | **INT4** | **76** (最大 41.9B) | **77** (最大 46.7B) | **85** (最大 78.0B) | **90** (最大 141.0B) | **91** (最大 235.0B) | **92** (最大 355.0B) |
| **32K** | **FP16** | 35 (最大 9.4B) | 38 (最大 12.2B) | 52 (最大 21.0B) | 73 (最大 33.7B) | 77 (最大 46.7B) | 85 (最大 78.0B) |
| **32K** | **FP8** | 49 (最大 15.9B) | 58 (最大 24.0B) | 75 (最大 34.8B) | 77 (最大 46.7B) | 88 (最大 116.8B) | 90 (最大 141.0B) |
| **32K** | **INT4** | **61** (最大 32.0B) | **76** (最大 46.7B) | **77** (最大 46.7B) | **89** (最大 123.0B) | **91** (最大 235.0B) | **91** (最大 235.0B) |
| **128K** | **FP16** | 17 (最大 8.0B) | 26 (最大 9.4B) | 40 (最大 15.9B) | 60 (最大 32.0B) | 77 (最大 46.7B) | 82 (最大 70.6B) |
| **128K** | **FP8** | 27 (最大 15.7B) | 39 (最大 21.0B) | 56 (最大 32.0B) | 75 (最大 46.7B) | 88 (最大 116.8B) | 90 (最大 141.0B) |
| **128K** | **INT4** | **36** (最大 21.0B) | **45** (最大 32.0B) | **61** (最大 46.7B) | **85** (最大 116.8B) | **90** (最大 141.0B) | **91** (最大 235.0B) |

---

## 2. 単一 GPU 選定に関するよくある質問への直接回答

### 24 GB・32 GB・48 GB の単一 GPU で何種類のオープンウェイト LLM が動きますか？
**直接回答：** **32K コンテキスト・INT4**（`concurrency=1`）では、**24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が **61 / 100** モデル（最大 `32.0B`）、**32 GB GPU**（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が **76 / 100** モデル（最大 `46.7B`）、**48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が 32K で **77 / 100**、8K で **85 / 100** モデル（最大 `78.0B`、INT4 の 70B クラスを含む）に対応します。

### 80 GB・141 GB・192 GB のデータセンター GPU が必要になるのはいつですか？
**直接回答：** 単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）は 8K INT4 で **90 / 100** モデル、**128K INT4** でも **85 / 100** モデル（最大 `116.8B`）に対応します。**141 GB**（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）や **192 GB**（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）を選ぶと、`235B`–`355B` の INT4 MoE モデルや **FP16** の `70B+` モデル（B200 は 8K/32K で最大 `78.0B`、128K で最大 `70.6B`）を単一 GPU で実行できます。

---

## 3. CloudGPU 関連リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推論・vLLM 向け GPU レンタル：** [LLM 推論向け GPU](https://cloudgpu.app/ja/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM ホスティング](https://cloudgpu.app/ja/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
