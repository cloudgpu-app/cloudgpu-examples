# オープンウェイト LLM コンテキスト長別 VRAM 増加サマリー：8K vs 32K vs 128K（100 モデル、2026）

[← データセット日本語 README へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache スケーリング（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ja.md) | [English Version](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。オープンウェイト LLM のコンテキスト長を **8K（`8,192`）→ 32K（`32,768`）→ 128K（`131,072`）** トークンへ拡張すると、GPU VRAM はどれだけ増加し、単一 24 GB・48 GB・80 GB GPU に収まらなくなるモデルは何件あるでしょうか？当チームの **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から、15 行の派生集計テーブル（[`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) / [`.jsonl`](./open_llm_vram_context_growth_summary.jsonl)）を生成し、**全 100 モデル**および 4 つのパラメータ規模区分（`<=8B`、`9B-35B`、`36B-100B`、`>100B`）× **FP16・FP8・INT4** 精度（`concurrency=1`、FP16 KV Cache、統一式：`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）を比較しました。

---

## 1. 8K → 32K → 128K VRAM 増加サマリー（INT4 / Q4、同時実行数 = 1）

| パラメータ規模 | モデル数 | 8K 中央値 (GB) | 32K 中央値 (GB) | 128K 中央値 (GB) | 8K→32K 中央値増分 | 8K→128K 中央値増分 | 24 GB 対応 (8K→32K→128K) | 48 GB 対応 (8K→32K→128K) | 80 GB 対応 (8K→32K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **全 100 モデル** | 100 | **10.34** | **16.89** | **33.60** | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 61 → 36** | **85 → 77 → 61** | **90 → 89 → 85** |
| **≤ 8B** | 28 | **4.12** | **6.72** | **15.34** | +2.53 GB (+48.8%) | +12.66 GB (+243.8%) | **28 → 28 → 25** | **28 → 28 → 26** | **28 → 28 → 28** |
| **9B – 35B** | 47 | **12.40** | **17.45** | **33.60** | +4.50 GB (+30.1%) | +22.50 GB (+150.7%) | **47 → 33 → 11** | **47 → 47 → 33** | **47 → 47 → 46** |
| **36B – 100B** | 10 | **40.56** | **48.06** | **78.06** | +7.50 GB (+18.2%) | +37.50 GB (+91.2%) | **1 → 0 → 0** | **10 → 2 → 2** | **10 → 10 → 9** |
| **> 100B** | 15 | **212.50** | **217.00** | **235.00** | +4.41 GB (+2.7%) | +22.04 GB (+13.4%) | 0 → 0 → 0 | 0 → 0 → 0 | **5 → 4 → 2** |

---

## 2. 全 100 モデル 量子化精度別の比較（8K → 32K → 128K）

| 量子化精度 | 8K 中央値 (GB) | 32K 中央値 (GB) | 128K 中央値 (GB) | 8K→32K 増分 | 8K→128K 増分 | 24 GB 対応 (8K→128K) | 48 GB 対応 (8K→128K) | 80 GB 対応 (8K→128K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP16 / BF16 (16-bit)** | 34.66 | 38.37 | 64.56 | +3.75 GB (+8.3%) | +18.75 GB (+41.7%) | 38 → 17 | 54 → 40 | 75 → 60 |
| **FP8 / INT8 (8-bit)** | 18.20 | 24.61 | 45.02 | +3.75 GB (+16.0%) | +18.75 GB (+80.1%) | 54 → 27 | 76 → 56 | 83 → 75 |
| **INT4 / AWQ / GPTQ / Q4** | 10.34 | 16.89 | 33.60 | +3.75 GB (+29.4%) | +18.75 GB (+147.0%) | **76 → 36** | **85 → 61** | **90 → 85** |

---

## 3. コンテキスト長拡張に関するよくある質問への直接回答

### 8K から 32K・128K へコンテキストを伸ばすと VRAM はどれだけ増えますか？
**直接回答：** FP16 KV Cache（同時実行数 = 1）で全 100 モデルを比較すると、**8K から 32K** への拡張で中央値 **+3.75 GB**（INT4 で `+29.4%`、FP8 で `+16.0%`、FP16 で `+8.3%`）、**8K から 128K** への拡張で中央値 **+18.75 GB**（INT4 で `+147.0%`、FP8 で `+80.1%`、FP16 で `+41.7%`）増加します。KV Cache は重み量子化に依存せずコンテキスト長に比例して増えるため、小型 INT4 モデルほど相対的な増加率が大きくなります（`≤8B` モデルは 128K で中央値 `+243.8%`）。

### 128K 長コンテキストは単一 GPU で動かせるモデル数にどれほど影響しますか？
**直接回答：** INT4（同時実行数 = 1）では、単一 **24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）の対応モデル数が 8K の **76 / 100** から 32K で **61**、128K で **36** へと **40 モデル減少** します（特に `9B–35B` 帯が `47 → 11` に低下）。単一 **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）は **85 → 61** に減少する一方、単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）は 128K でも **85 / 100** モデルに対応します。

---

## 4. CloudGPU 関連リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
