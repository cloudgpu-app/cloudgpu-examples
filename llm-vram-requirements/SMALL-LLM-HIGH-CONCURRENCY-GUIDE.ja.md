# 小型 LLM（1B–14B）高並列サービング VRAM ガイド：24GB・32GB 単一 GPU 選定（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV ガイド](./KV-CACHE-VRAM-GUIDE.ja.md) | [単一 GPU 選定ガイド](./GPU-TIER-SELECTION-GUIDE.ja.md)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。1B–14B クラスの小型オープンウェイト LLM は INT4 重みサイズが `0.5–7.4 GB` と非常に軽量なため、**長文コンテキスト＋高並列サービング**時の VRAM 消費量を過小評価しがちです。**32K–128K コンテキスト・同時実行数 4** の条件では、KV Cache がモデル重みの **5 倍〜30 倍** に達することがあります。

以下の数値はすべて **100 モデル公開データセット**（`open_llm_vram_concurrency_fp8kv.csv`）から直接算出しており、[CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式（`合計 VRAM = モデル重み + KV Cache + 1 GB + 重みの 5%`）に基づいています。

---

## 1. 代表的な小型 LLM 10 種（1B–14B）の同時実行数 4 VRAM 比較（INT4 重み、FP16 vs FP8 KV）

| 小型 LLM | パラメータ数 | INT4 重み (GB) | 32K FP16 KV 合計 | 32K FP8 KV 合計 | 128K FP16 KV 合計 | 128K FP8 KV 合計 | モデル別 VRAM 詳細ページ |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-14B** | 14.8B | 7.40 | 28.77 GB | **18.77 GB** | 88.77 GB | 48.77 GB | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 7.33 | 33.70 GB | **21.20 GB** | 108.70 GB | 58.70 GB | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **Gemma 3 12B** | 12.2B | 6.10 | 55.41 GB | 31.41 GB | 199.41 GB | 103.41 GB | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen3-8B** | 8.2B | 4.10 | **23.30 GB** | **14.30 GB** | 77.30 GB | 41.30 GB | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Llama 3.1 8B Instruct** | 8.03B | 4.01 | **21.22 GB** | **13.22 GB** | 69.22 GB | 37.22 GB | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen 2.5 7B Instruct** | 7.6B | 3.80 | **11.99 GB** | **8.49 GB** | 32.99 GB | **18.99 GB** | [/vram/qwen2-5-7b](https://cloudgpu.app/vram/qwen2-5-7b) |
| **Gemma 3 4B** | 4.3B | 2.15 | **20.26 GB** | **11.76 GB** | 71.26 GB | 37.26 GB | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |
| **Qwen3-4B** | 4.0B | 2.00 | **21.10 GB** | **12.10 GB** | 75.10 GB | 39.10 GB | [/vram/qwen3-4b](https://cloudgpu.app/vram/qwen3-4b) |
| **Llama 3.2 3B Instruct** | 3.21B | 1.60 | **16.69 GB** | **9.69 GB** | 58.69 GB | 30.69 GB | [/vram/llama-3-2-3b](https://cloudgpu.app/vram/llama-3-2-3b) |
| **Gemma 3 1B Instruct** | 1.0B | 0.50 | **4.78 GB** | **3.15 GB** | **14.53 GB** | **8.03 GB** | [/vram/gemma-3-1b](https://cloudgpu.app/vram/gemma-3-1b) |

*太字の数値は単一 **24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まる構成です。*

---

## 2. 小型 LLM の高並列サービングに関するよくある質問と直接回答

### Q1. 24 GB GPU（RTX 4090）1 枚で、Qwen3-14B や Phi-4 Reasoning を 32K コンテキスト・同時実行数 4 で動かせますか？
**直接回答：** はい、**INT4 重み**に加えて **FP8 KV Cache**（vLLM / SGLang の `--kv-cache-dtype fp8`）を有効にすれば可能です：
- **Qwen3-14B（32K・同時実行数 4）：** FP16 KV の **28.77 GB** から FP8 KV の **18.77 GB** へ削減され、単一 **24 GB [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** に余裕をもって収まります。
- **Phi-4 Reasoning 14B（32K・同時実行数 4）：** FP16 KV の **33.70 GB** から FP8 KV の **21.20 GB** へ削減され、単一 **24 GB GPU** で稼働できます。

### Q2. 128K コンテキスト・同時実行数 4 を単一 24 GB GPU で処理できる 7B–8B モデルはどれですか？
**直接回答：** **Qwen 2.5 7B Instruct**（INT4 重み＋FP8 KV）は、**128K コンテキスト・同時実行数 4** でも合計 **18.99 GB** で収まり、単一 **24 GB GPU** で運用可能です。一方、**Llama 3.1 8B**（**37.22 GB**）や **Qwen3-8B**（**41.30 GB**）は、FP8 KV を使っても同条件で **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）が必要になります。

### Q3. なぜ Gemma 3 12B は Qwen3-14B よりパラメータが少ないのに、高並列時の VRAM 消費量が大きいのですか？
**直接回答：** **Gemma 3 12B** は INT4 重みこそ **6.10 GB**（Qwen3-14B は **7.40 GB**）と小さいものの、GQA アテンション構造上 1 トークンあたりの KV ヘッド数・層数による KV 消費が大きいためです。**32K・同時実行数 4** では FP16 KV で **55.41 GB**、FP8 KV でも **31.41 GB**（**32 GB [RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** 相当）となり、Qwen3-14B（**28.77 GB** / **18.77 GB**）を上回ります。

---

## 3. 関連 CloudGPU リソース

- **オンライン VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **クラウド GPU レンタル一覧：** [https://cloudgpu.app/ja/rent-gpu](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）。*
