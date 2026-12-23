# 128K 長コンテキスト オープンウェイト LLM VRAM サマリー（100 モデル、2026）

[← データセット日本語 README へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache スケーリング（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ja.md) | [English Version](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。オープンウェイト LLM を **128K コンテキスト（`131,072` トークン、同時実行数 = 1、FP16 KV Cache）** で動かすには何 GB の GPU VRAM が必要で、そのうち KV Cache はどれだけの割合を占めるでしょうか？当チームの **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から、15 行の派生 128K 長コンテキスト集計テーブル（[`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) / [`.jsonl`](./open_llm_vram_128k_long_context_summary.jsonl)）を生成し、**全 100 モデル**および 4 つのパラメータ規模区分（`<=8B`、`9B-35B`、`36B-100B`、`>100B`）× **FP16・FP8・INT4** 精度を整理しました（統一式：`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）。

---

## 1. 128K 長コンテキスト 総 VRAM と KV Cache 比率（INT4 / Q4、同時実行数 = 1）

| パラメータ規模 | モデル数 | 中央値総 VRAM (GB) | 中央値 KV Cache (GB) | 中央値 KV 比率 (%) | 24 GB 対応 | 48 GB 対応 | 80 GB 対応 | 141 GB (H200) 対応 | 192 GB (B200) 対応 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **全 100 モデル** | 100 | **33.60** | 20.00 | **63.5%** | **36** | **61** | **85** | **90** | **91** |
| **≤ 8B** | 28 | **15.34** | 13.50 | **75.7%** | **25** | **26** | **28** | **28** | **28** |
| **9B – 35B** | 47 | **33.60** | 24.00 | **64.1%** | **11** | **33** | **46** | **47** | **47** |
| **36B – 100B** | 10 | **78.06** | 40.00 | **50.9%** | 0 | **2** | **9** | **10** | **10** |
| **> 100B** | 15 | **235.00** | 23.50 | **12.6%** | 0 | 0 | **2** | **5** | **6** |

---

## 2. 128K コンテキストにおける全 100 モデルの精度別比較

| 量子化精度 | 最小 VRAM (GB) | 中央値 VRAM (GB) | 最大 VRAM (GB) | 中央値 KV 比率 (%) | 24 GB 対応 | 48 GB 対応 | 80 GB 対応 | 141 GB 対応 | 192 GB 対応 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 3.53 | **64.56** | 2109.58 | 31.4% | 17 | 40 | 60 | 77 | 82 |
| **FP8 / INT8 (8-bit)** | 3.01 | **45.02** | 1059.58 | 47.4% | 27 | 56 | 75 | 88 | 90 |
| **INT4 / AWQ / GPTQ / Q4** | 2.76 | **33.60** | 534.58 | 63.5% | **36** | **61** | **85** | **90** | **91** |

---

## 3. 128K 長コンテキスト VRAM に関するよくある質問への直接回答

### なぜ 128K コンテキストでは KV Cache が VRAM の大半を占めるのですか？
**直接回答：** 128K コンテキスト・FP16 KV Cache の条件では、INT4 の全 100 モデルにおいて KV Cache だけで総 VRAM の中央値 **63.5%** を占めます（`≤8B` で **75.7%**、`9B–35B` で **64.1%**、`36B–100B` で **50.9%**）。重みを FP16 から INT4 に量子化すると重みメモリは 1/4 になりますが、FP16 KV Cache は変わらないため、小〜中容量 GPU で 128K を動かす場合は **FP8 KV Cache** の併用が必要になるケースが多くなります。

### 128K コンテキストで 100 モデルの大多数をカバーできる単一 GPU はどれですか？
**直接回答：** 128K・INT4（同時実行数 = 1）では、単一 **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が **61 / 100 モデル**、単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が **85 / 100 モデル**（`36B–100B` 帯 10 モデル中 9 モデルを含む）、単一 **141 GB [H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)** が **90 / 100 モデル**（`≤100B` モデルを 100% カバー）に対応します。

---

## 4. CloudGPU 関連リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
