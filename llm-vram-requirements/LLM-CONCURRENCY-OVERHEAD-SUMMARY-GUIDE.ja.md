# LLM 同時実行オーバーヘッド概要：1 → 4 同時ユーザーでの VRAM 増加ベンチマーク（100 オープンウェイトモデル、2026）

[← データセット日本語 README へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [FP8 KV 削減概要（c=4）](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ja.md) | [English Version](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。オープンウェイト LLM を **1 ユーザーから 4 同時ユーザーへ拡張する際**、追加でどれだけの GPU VRAM が必要になるでしょうか？当チームの **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv` および `open_llm_vram_concurrency_fp8kv.csv`）から、20 行の派生集計テーブル（[`open_llm_vram_concurrency_overhead_summary.csv`](./open_llm_vram_concurrency_overhead_summary.csv) / [`.jsonl`](./open_llm_vram_concurrency_overhead_summary.jsonl)）を生成し、INT4 重みにおける **32K・128K** コンテキスト長・**FP16 vs FP8 KV Cache** 条件での **同時実行 1 → 4 の VRAM 増加幅** を定量化しました（統一式：`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）。

---

## 1. 全 100 モデル 同時実行 1 → 4 の VRAM 増加サマリー（INT4 重み）

| コンテキスト長 | KV Cache 精度 | c=1 中央値 VRAM (GB) | c=4 中央値 VRAM (GB) | 中央値追加 VRAM (GB) | 平均増加率 (%) | 単一 24 GB 対応 (c=1 → c=4) | 単一 48 GB 対応 (c=1 → c=4) | 単一 80 GB 対応 (c=1 → c=4) |
|---|---|---:|---:|---:|---:|---|---|---|
| **32K** | **FP16 KV** | 16.89 | 33.60 | **+15.00** | **+93.72%** | 61 → **36** | 77 → **61** | 89 → **85** |
| **32K** | **FP8 KV** | 16.89 | 23.01 | **+5.00** | **+31.24%** | 61 → **56** | 77 → **76** | 89 → **88** |
| **128K** | **FP16 KV** | 33.60 | 95.75 | **+60.00** | **+174.06%** | 36 → **7** | 61 → **19** | 85 → **39** |
| **128K** | **FP8 KV** | 33.60 | 55.86 | **+20.00** | **+58.02%** | 36 → **18** | 61 → **43** | 85 → **62** |

---

## 2. 同時実行スケーリングに関するよくある質問への直接回答

### 128K コンテキストで 4 同時ユーザーを処理するには追加で何 GB の VRAM が必要ですか？
**直接回答：** 全 100 モデルの INT4 重み + **FP16 KV Cache** 構成では、128K コンテキストを 1 同時実行から 4 同時実行へ増やすと総 VRAM の中央値が **+60.00 GB** 増加し（平均増加率 **+174.06%**）、単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）で動作するモデル数は **85 モデルから 39 モデルへ減少** します。

### FP8 KV Cache を有効にすると同時実行の VRAM 増加をどれだけ抑えられますか？
**直接回答：** vLLM / SGLang で **FP8 KV Cache**（`--kv-cache-dtype fp8`）を有効にすると、32K コンテキストにおける 1→4 同時実行の追加 VRAM 中央値は **+15.00 GB** から **+5.00 GB** へ縮小し（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) などの単一 **24 GB GPU** で **61 モデル中 56 モデル**を維持）、128K コンテキストでは **+60.00 GB** から **+20.00 GB** へ抑えられます。その結果、単一 **48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** の対応モデル数は **19 から 43** へ、単一 **80 GB GPU** は **39 から 62** へ回復します。

---

## 3. CloudGPU 関連リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推論・vLLM 向け GPU レンタル：** [LLM 推論向け GPU](https://cloudgpu.app/ja/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM ホスティング](https://cloudgpu.app/ja/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
