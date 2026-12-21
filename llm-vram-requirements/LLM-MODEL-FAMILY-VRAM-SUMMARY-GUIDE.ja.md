# モデルファミリー別オープンウェイト LLM VRAM サマリーガイド（100 モデル、32K コンテキスト、2026）

[← 日本語データセット総覧へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [パラメータ規模別 VRAM（日本語）](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ja.md) | [Dense vs MoE アーキテクチャ VRAM（日本語）](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ja.md)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。**32K コンテキスト**において、主要なオープンウェイトモデルファミリーごとにどれだけの GPU VRAM が必要でしょうか？当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_dataset.csv`）から 30 行の派生モデルファミリー別サマリー表（[`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) / [`.jsonl`](./open_llm_vram_model_family_summary.jsonl)）を作成し、**Qwen (24)・DeepSeek (12)・Llama (11)・Mistral / Mixtral (11)・Gemma (7)・Phi (6)・GLM (4)・GPT-OSS (2)・Kimi (1)・その他オープンウェイト (22)** の FP16・FP8・INT4 における VRAM 範囲と単一 GPU 適合数を集計しました（計算式：`総 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`、同時実行数 1、FP16 KV Cache）。

---

## 1. INT4 / Q4 モデルファミリー別 VRAM 範囲・単一 GPU 適合数（32K コンテキスト）

| モデルファミリー | モデル数 | 最小 VRAM (GB) | 中央値 VRAM (GB) | 最大 VRAM (GB) | 24 GB 適合 | 48 GB 適合 | 80 GB 適合 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen** | 24 | 1.63 | 14.73 | 260.75 | **15** | **20** | **22** |
| **DeepSeek** | 12 | 2.66 | 20.49 | 355.42 | **6** | **7** | **8** |
| **Llama** | 11 | 2.65 | 48.06 | 229.38 | **4** | **5** | **9** |
| **Mistral / Mixtral** | 11 | 8.81 | 18.60 | 82.03 | **8** | **9** | **10** |
| **Gemma** | 7 | 2.34 | 16.33 | 30.88 | **5** | **7** | **7** |
| **Phi** | 6 | 7.02 | 14.96 | 27.00 | **5** | **6** | **6** |
| **GLM** | 4 | 7.19 | 41.05 | 198.88 | **2** | **2** | **3** |
| **GPT-OSS** | 2 | 13.53 | 39.05 | 64.57 | **1** | **1** | **2** |
| **Kimi** | 1 | 528.14 | 528.14 | 528.14 | 0 | 0 | 0 |
| **その他オープンウェイト** | 22 | 4.83 | 10.86 | 51.95 | **15** | **20** | **22** |

---

## 2. モデルファミリー別 VRAM のよくある質問への直接回答

### 32K コンテキスト・INT4 で、単一 48GB または 80GB GPU に 100% 収まるファミリーは？
**直接回答：** 32K・INT4 において、**Gemma 全 7 モデル**（最大 `30.88 GB`）と **Phi 全 6 モデル**（最大 `27.00 GB`）はすべて単一 **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まります。単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）では、**GPT-OSS 全 2 モデル**（20B & 120B、最大 `64.57 GB`）および **その他オープンウェイト全 22 モデル**（最大 `51.95 GB`）も 100% 単一 GPU で動作します。

### 単一 24GB GPU（RTX 4090 / RTX 3090）で選択肢が最も多いファミリーは？
**直接回答：** **Qwen**（32K・INT4 で `15 / 24` モデルが 24 GB 適合）、**その他オープンウェイト**（`15 / 22`）、**Mistral / Mixtral**（`8 / 11`）、**DeepSeek**（`6 / 12`、主に R1-Distill および Lite 系）、**Gemma**（`5 / 7`）、**Phi**（`5 / 6`）です。DeepSeek・Qwen・Llama・GLM・Kimi の超大型 MoE モデルには 80GB+ 単一 GPU またはマルチ GPU 構成が必要です。

---

## 3. 関連 CloudGPU リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **ファミリー別詳細ガイド：** [DeepSeek-R1](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ja.md) · [Qwen3](./QWEN3-FAMILY-VRAM-GUIDE.ja.md) · [Llama 3 & 4](./LLAMA-3-AND-4-VRAM-GUIDE.ja.md) · [Gemma 3 & Mistral](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ja.md) · [GPT-OSS](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.ja.md) · [GLM-4.5 & Kimi K2](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ja.md)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ガイドは **CloudGPU チーム**（`https://cloudgpu.app`）がメンテナンスしています。*
