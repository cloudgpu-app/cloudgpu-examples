# 同時実行数=4 単一 GPU ティア別 VRAM カバレッジ概要：FP16 KV vs FP8 KV（100 オープンウェイト LLM、2026）

[← データセット日本語 README へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [単一 GPU ティア別カバレッジ（c=1）](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md) | [English Version](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**32K・128K** コンテキスト長において、単一の **24 GB・32 GB・48 GB・80 GB・141 GB・192 GB GPU** で **4 同時ユーザー（`concurrency=4`）** を処理できるオープンウェイト LLM は何種類あり、**FP8 KV Cache** によって何モデル増えるでしょうか？当チームの **1,200 行同時実行データセット**（`open_llm_vram_concurrency_fp8kv.csv`）から、12 行の派生カバレッジ集計テーブル（[`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) / [`.jsonl`](./open_llm_vram_c4_gpu_tier_coverage_summary.jsonl)）を生成し、**32K・128K** × **FP16・FP8・INT4** 重み × **FP16 vs FP8 KV Cache** を整理しました（統一式：`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）。

---

## 1. 同時実行数=4 単一 GPU モデルカバレッジ（100 モデル、FP16 KV vs FP8 KV）

| コンテキスト | 重み精度 | KV Cache | 24 GB ([4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 32 GB ([5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 48 GB ([L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 80 GB ([A100](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 141 GB ([H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) | 192 GB ([B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **32K** | FP16 | FP16 | 17 | 26 | 40 | 60 | 77 | 82 |
| **32K** | FP16 | **FP8** | 25 | 34 | 49 | 62 | 77 | 85 |
| **32K** | FP8 | FP16 | 27 | 39 | 56 | 75 | 88 | 90 |
| **32K** | FP8 | **FP8** | 39 | 50 | 61 | 77 | 88 | 90 |
| **32K** | INT4 | FP16 | 36 | 45 | 61 | 85 | 90 | 91 |
| **32K** | INT4 | **FP8** | **56** | **62** | **76** | **88** | **91** | **91** |
| **128K** | FP16 | FP16 | 5 | 6 | 16 | 28 | 56 | 61 |
| **128K** | FP16 | **FP8** | 6 | 15 | 27 | 43 | 73 | 76 |
| **128K** | FP8 | FP16 | 6 | 8 | 19 | 36 | 60 | 72 |
| **128K** | FP8 | **FP8** | 16 | 21 | 36 | 57 | 75 | 87 |
| **128K** | INT4 | FP16 | 7 | 11 | 19 | 39 | 63 | 75 |
| **128K** | INT4 | **FP8** | **18** | **25** | **43** | **62** | **88** | **90** |

---

## 2. 同時実行数=4 単一 GPU 選定に関するよくある質問への直接回答

### 24 GB や 48 GB の単一 GPU で同時実行数=4 に対応できるモデル数は？
**直接回答：** **32K コンテキスト・INT4** では、**FP8 KV Cache**（vLLM / SGLang の `--kv-cache-dtype fp8`）を有効にすることで、単一 **24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）の対応モデル数が **36 → 56 / 100 モデル**（`+20 モデル`）、単一 **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が **61 → 76 / 100 モデル**（`+15 モデル`）へ増えます。**128K・INT4** では、FP8 KV Cache により 48 GB 単一 GPU の対応数が **19 → 43 / 100 モデル** と 2 倍以上に拡大します。

### 4 同時実行・128K コンテキストで大多数のモデルを動かせる単一 GPU は？
**直接回答：** **128K コンテキスト（`concurrency=4`）・INT4 重み + FP8 KV Cache** の構成では、単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が **62 / 100 モデル**（FP16 KV は 39）、単一 **141 GB [H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** が **88 / 100 モデル**（FP16 KV は 63）、単一 **192 GB [B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** が **90 / 100 モデル** に対応します。

---

## 3. CloudGPU 関連リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推論・vLLM 向け GPU レンタル：** [LLM 推論向け GPU](https://cloudgpu.app/ja/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM ホスティング](https://cloudgpu.app/ja/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
