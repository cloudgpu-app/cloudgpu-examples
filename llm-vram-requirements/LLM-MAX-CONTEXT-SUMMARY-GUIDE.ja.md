# 単一 GPU 最大コンテキスト容量サマリーガイド（24GB〜192GB VRAM、FP16 vs FP8 KV Cache）

[← 日本語データセット総覧へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [量子化 VRAM 削減概要（日本語）](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ja.md)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。本ガイドは、公開データセット内の **100 種類のオープンウェイト LLM** のうち、**24GB・32GB・48GB・80GB・141GB・192GB** の 6 つの VRAM クラスにおいて、単一 GPU で **8K・32K・128K・256K コンテキスト** を動作させられるモデル数を、**FP16 KV Cache** と **FP8 KV Cache** で比較・集計したものです（出典：`open_llm_vram_max_context_by_gpu.csv` および `open_llm_vram_max_context_summary.csv`）。

- **構造化データ：** [open_llm_vram_max_context_summary.csv](./open_llm_vram_max_context_summary.csv) | [open_llm_vram_max_context_summary.jsonl](./open_llm_vram_max_context_summary.jsonl)
- **オンライン VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金と在庫（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金・在庫は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 主要な直接回答（一目でわかるまとめ）

1. **単一 24GB GPU（RTX 3090 / RTX 4090）、INT4/Q4：**
   - 8K コンテキストで **76 / 100 モデル**、32K（FP16 KV）で **61 / 100**、128K（FP16 KV）で **36 / 100** が収まります。
   - **FP8 KV Cache** を有効にすると、24GB 単一 GPU での 128K 対応数は **36 → 56 モデル（+20 モデル）**、256K 対応数は **18 → 36 モデル（2 倍）** に増加します。
2. **単一 32GB GPU（RTX 5090）vs 48GB GPU（RTX 4090 48GB / L40S）、INT4/Q4：**
   - **32GB：** 8K で **77**、32K（FP16 KV）で **76**、128K で **45**（FP8 KV なら **62**）モデルが収まります。
   - **48GB：** 8K で **85**、32K（FP16 KV）で **77**（FP8 KV なら **85**）、128K で **61**（FP8 KV なら **76**）モデルが収まります。
3. **単一 80GB（A100/H100）・141GB（H200）・192GB（B200）GPU：**
   - **80GB INT4/Q4：** 8K で **90**、128K で **85**（FP8 KV なら **88**）モデルに対応。
   - **141GB INT4/Q4：** 8K で **91**、128K で **90**（FP8 KV なら **91**）モデルに対応。
   - **192GB INT4/Q4：** 8K で **92**、128K で **91** モデルに対応。さらに **FP16/BF16** でも 8K で **85**、128K で **82**（FP8 KV なら **85**）モデルが単一 GPU に収まります。

---

## INT4 / Q4 単一 GPU 最大コンテキスト集計（100 モデル）

| GPU VRAM | 代表 GPU | KV Cache | 8K 適合 | 32K 適合 | 128K 適合 | 256K 適合 | 適合モデルの最大トークン中央値 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **24 GB** | RTX 3090 / RTX 4090 | FP16 KV | 76 | 61 | 36 | 18 | 118,013 |
| **24 GB** | RTX 3090 / RTX 4090 | FP8 KV | 76 | 75 | 56 | 36 | 236,027 |
| **32 GB** | RTX 5090 | FP16 KV | 77 | 76 | 45 | 25 | 167,706 |
| **32 GB** | RTX 5090 | FP8 KV | 77 | 77 | 62 | 45 | 335,413 |
| **48 GB** | RTX 4090 48GB / L40S | FP16 KV | 85 | 77 | 61 | 43 | 265,355 |
| **48 GB** | RTX 4090 48GB / L40S | FP8 KV | 85 | 85 | 76 | 61 | 530,710 |
| **80 GB** | A100 80GB / H100 80GB | FP16 KV | 90 | 89 | 85 | 62 | 456,556 |
| **80 GB** | A100 80GB / H100 80GB | FP8 KV | 90 | 90 | 88 | 85 | 913,112 |
| **141 GB** | H200 141GB | FP16 KV | 91 | 91 | 90 | 88 | 874,840 |
| **141 GB** | H200 141GB | FP8 KV | 91 | 91 | 91 | 90 | 1,749,680 |
| **192 GB** | B200 192GB | FP16 KV | 92 | 91 | 91 | 90 | 1,204,944 |
| **192 GB** | B200 192GB | FP8 KV | 92 | 91 | 91 | 91 | 2,409,889 |

---

## FP8 / INT8 および FP16 / BF16 の単一 GPU 128K 対応数（FP16 KV → FP8 KV）

| GPU VRAM | FP8 重み（8K 適合） | FP8 重み（128K 適合：FP16→FP8 KV） | FP16 重み（8K 適合） | FP16 重み（128K 適合：FP16→FP8 KV） |
| :--- | ---: | ---: | ---: | ---: |
| **24 GB** | 54 | 27 → 39 | 38 | 17 → 25 |
| **32 GB** | 59 | 39 → 50 | 42 | 26 → 34 |
| **48 GB** | 76 | 56 → 61 | 54 | 40 → 49 |
| **80 GB** | 83 | 75 → 77 | 75 | 60 → 62 |
| **141 GB** | 89 | 88 → 88 | 77 | 77 → 77 |
| **192 GB** | 90 | 90 → 90 | 85 | 82 → 85 |

---

## 計算式と関連ツール

$$\text{Total VRAM} = \text{Weights} + \text{KV Cache} + 1.0\text{ GB} + 0.05 \times \text{Weights}$$

任意のモデル・GPU の正確な最大コンテキスト長は [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) で計算できます。最新料金とリアルタイム在庫は [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4) および [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*本ガイドは **CloudGPU チーム**（`https://cloudgpu.app`）がメンテナンスしています。*
