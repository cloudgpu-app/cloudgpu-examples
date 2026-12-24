# オープンウェイト LLM VRAM 内訳サマリー：重み vs KV Cache vs オーバーヘッド（100 モデル、2026）

[← データセット日本語 README へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [コンテキスト長別 VRAM 増加（8K→128K）](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ja.md) | [English Version](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。オープンウェイト LLM を推論する際、GPU VRAM は **モデル重み・KV Cache・ランタイムオーバーヘッド** のどこに消費されているのでしょうか？当チームの **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から、9 行の派生内訳テーブル（[`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) / [`.jsonl`](./open_llm_vram_component_breakdown_summary.jsonl)）を生成し、**8K・32K・128K** コンテキスト長 × **FP16・FP8・INT4** 重み精度における構成比を定量化しました（`concurrency=1`、FP16 KV Cache、統一式：`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）。

---

## 1. 100 モデルの中央値 VRAM 内訳（同時実行数 = 1）

| コンテキスト | 精度 | 中央値総 VRAM (GB) | 中央値重み (GB) | 重み比率 (%) | 中央値 KV Cache (GB) | KV 比率 (%) | 中央値オーバーヘッド (GB) | オーバーヘッド比率 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **8K** | **FP16** | 34.66 | 31.40 | **89.3%** | 1.25 | 2.8% | 2.57 | 7.4% |
| **8K** | **FP8** | 18.20 | 15.70 | **84.0%** | 1.25 | 5.3% | 1.79 | 9.6% |
| **8K** | **INT4** | 10.34 | 7.85 | **75.0%** | 1.25 | 9.8% | 1.39 | 12.9% |
| **32K** | **FP16** | 38.37 | 31.40 | **82.6%** | 5.00 | 10.3% | 2.57 | 6.2% |
| **32K** | **FP8** | 24.61 | 15.70 | **72.9%** | 5.00 | 18.4% | 1.79 | 7.1% |
| **32K** | **INT4** | 16.89 | 7.85 | **59.0%** | 5.00 | **30.3%** | 1.39 | 8.8% |
| **128K** | **FP16** | 64.56 | 31.40 | **64.2%** | 20.00 | **31.4%** | 2.57 | 4.8% |
| **128K** | **FP8** | 45.02 | 15.70 | **48.4%** | 20.00 | **47.4%** | 1.79 | 4.8% |
| **128K** | **INT4** | 33.60 | 7.85 | **32.5%** | 20.00 | **63.5%** | 1.39 | 4.8% |

---

## 2. LLM メモリ構成に関するよくある質問への直接回答

### LLM の VRAM のうち、モデル重みと KV Cache はそれぞれ何％を占めますか？
**直接回答：** **8K コンテキスト**（`concurrency=1`）では、すべての精度で **モデル重み** が大半を占め（FP16 で中央値 **89.3%**、FP8 で **84.0%**、INT4 で **75.0%**）、FP16 KV Cache は **10% 未満**（`2.8%–9.8%`）にとどまります。一方 **128K コンテキスト** では量子化モデルで比率が逆転し、**FP8** では重み（**48.4%**）と KV Cache（**47.4%**）がほぼ半々、**INT4** では **KV Cache（63.5%）** が **モデル重み（32.5%）** の約 2 倍になります。

### 重みと KV Cache 以外に、ランタイムオーバーヘッドはどれだけ見積もるべきですか？
**直接回答：** CloudGPU 計算機の統一式（`オーバーヘッド = 1.0 GB + 5% × 重み`）では、中央値オーバーヘッドは INT4 で **1.39 GB**、FP8 で **1.79 GB**、FP16 で **2.57 GB** です。8K 短コンテキストの INT4 モデルでは総 VRAM の **12.9%** を占めますが、128K 長コンテキストでは KV Cache の拡大に伴い **4.8%** まで低下します。

---

## 3. CloudGPU 関連リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推論・vLLM 向け GPU レンタル：** [LLM 推論向け GPU](https://cloudgpu.app/ja/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM ホスティング](https://cloudgpu.app/ja/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
