# オープンウェイト LLM 量子化による VRAM 削減サマリーガイド（FP16 → FP8・INT4、100 モデル対象、2026）

[← 日本語データセット総覧へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [量子化 VRAM ガイド（日本語）](./QUANTIZATION-VRAM-GUIDE.ja.md) | [単一 GPU 最大コンテキスト（日本語）](./MAX-CONTEXT-BY-GPU.ja.md)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。**KV Cache** と**ランタイムオーバーヘッド**を含めた場合、重みの量子化によって実際の総 VRAM はどれだけ削減できるのでしょうか？当社の **100 モデル・オープンウェイト LLM VRAM データセット**（`open_llm_vram_dataset.csv`）から、**8K・32K・128K** コンテキスト長における **FP16 → FP8（8-bit）** および **FP16 → INT4（4-bit）** の総 VRAM 削減量と単一 GPU 適合モデル数の変化を集計した 30 行の派生サマリー表（[`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_savings_summary.jsonl)）を作成しました（計算式：`総 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`、同時実行数 1、FP16 KV Cache）。

---

## 1. 100 モデル全体の量子化 VRAM 削減（8K / 32K / 128K コンテキスト）

| コンテキスト長 | 量子化パターン | FP16 総 VRAM 中央値 (GB) | 量子化後総 VRAM 中央値 (GB) | 削減量中央値 (GB) | 平均削減率 (%) | 24 GB 単一 GPU 適合数（FP16 → 量子化後） | 48 GB 単一 GPU 適合数（FP16 → 量子化後） | 80 GB 単一 GPU 適合数（FP16 → 量子化後） |
|---|---|---:|---:|---:|---:|---|---|---|
| **8K** | **FP16 → FP8** | 34.66 | 18.20 | 16.49 | **45.16%** | 38 → **54** | 54 → **76** | 75 → **83** |
| **8K** | **FP16 → INT4** | 34.66 | 10.34 | 24.73 | **67.73%** | 38 → **76** | 54 → **85** | 75 → **90** |
| **32K** | **FP16 → FP8** | 38.37 | 24.61 | 16.49 | **40.81%** | 35 → **49** | 52 → **75** | 73 → **77** |
| **32K** | **FP16 → INT4** | 38.37 | 16.89 | 24.73 | **61.22%** | 35 → **61** | 52 → **77** | 73 → **89** |
| **128K** | **FP16 → FP8** | 64.56 | 45.02 | 16.49 | **31.53%** | 17 → **27** | 40 → **56** | 60 → **75** |
| **128K** | **FP16 → INT4** | 64.56 | 33.60 | 24.73 | **47.29%** | 17 → **36** | 40 → **61** | 60 → **85** |

---

## 2. パラメータ規模別の量子化 VRAM 削減（32K コンテキスト）

| パラメータ規模 | モデル数 | 量子化パターン | FP16 中央値 (GB) | 量子化後中央値 (GB) | 削減量中央値 (GB) | 平均削減率 (%) | 24 GB 適合 | 48 GB 適合 | 80 GB 適合 |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **小型（1B–10B）** | 37 | FP16 → FP8 | 18.71 | 10.73 | 7.67 | 33.71% | 35 → 36 | 37 → 37 | 37 → 37 |
| **小型（1B–10B）** | 37 | FP16 → INT4 | 18.71 | 7.02 | 11.50 | 50.57% | 35 → **37** | 37 → 37 | 37 → 37 |
| **中型（11B–35B）** | 38 | FP16 → FP8 | 56.40 | 31.20 | 25.20 | 42.81% | 0 → 13 | 15 → **38** | 36 → 38 |
| **中型（11B–35B）** | 38 | FP16 → INT4 | 56.40 | 19.01 | 37.80 | 64.22% | 0 → **24** | 15 → **38** | 36 → 38 |
| **大型（36B–80B）** | 10 | FP16 → FP8 | 159.26 | 85.13 | 74.13 | 46.78% | 0 → 0 | 0 → 0 | 0 → 2 |
| **大型（36B–80B）** | 10 | FP16 → INT4 | 159.26 | 48.06 | 111.20 | 70.17% | 0 → 0 | 0 → 2 | 0 → **10** |
| **超大型（81B+）** | 15 | FP16 → FP8 | 847.00 | 427.00 | 420.00 | 49.27% | 0 → 0 | 0 → 0 | 0 → 0 |
| **超大型（81B+）** | 15 | FP16 → INT4 | 847.00 | 217.00 | 630.00 | 73.90% | 0 → 0 | 0 → 0 | 0 → 4 |

---

## 3. よくある質問への直接回答

### INT4 量子化で LLM の総 VRAM は本当に 75% 減りますか？
**直接回答：** モデル重み単体では 75% 減りますが、総 VRAM 全体では 75% にはなりません。100 モデルのデータセット全体では、**FP16 → INT4** による総 VRAM の平均削減率は 8K コンテキストで **67.73%**、32K で **61.22%**、128K では **47.29%** にとどまります。重みだけを量子化しても、FP16 KV Cache と固定 1 GB のランタイムオーバーヘッドは縮小しないためです。

### 単一 GPU で FP8 / INT4 量子化の恩恵が最も大きいモデル規模は？
**直接回答：** **11B–35B の中型モデル**（38 モデル）です。32K コンテキストでは、FP16 のままでは **38 モデル中 0 モデル**しか 24 GB GPU に収まりませんが、FP8 で **13 モデル**、INT4 で **24 モデル**が 24 GB 単一 GPU に収まります。さらに 48 GB GPU（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）では、FP8 または INT4 に量子化することで **全 38 モデルが単一 GPU で動作可能**になります。同様に **36B–80B クラス（10 モデル）** も、32K・INT4 であれば **全 10 モデルが 80 GB 単一 GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まります（FP16 では 0 モデル）。

---

## 4. 関連 CloudGPU リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU レンタルページ：** [RTX 4090 (24 GB)](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48 GB)](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ガイドは **CloudGPU チーム**（`https://cloudgpu.app`）がメンテナンスしています。*
