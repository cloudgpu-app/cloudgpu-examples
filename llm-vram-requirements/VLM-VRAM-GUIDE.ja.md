# マルチモーダル視覚言語モデル（VLM）VRAM ガイド：Qwen2.5-VL・InternVL3・Gemma 3・Llama 4・LLaVA（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./VLM-VRAM-GUIDE.md) | [简体中文](./VLM-VRAM-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。マルチモーダル視覚言語モデル（VLM）では、高解像度画像・複数ページ文書 OCR・動画フレームが数百〜数千の視覚トークンに展開されるため、実運用では 8K より **32K コンテキスト** 基準で VRAM を見積もる方が安全です。

以下の数値はすべて公開の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式（`合計 VRAM = 重み + KV Cache + 1 GB + 重みの 5%`）です。

---

## 1. オープンウェイト VLM 12 種の VRAM 要件（8K / 32K コンテキスト、同時実行数 = 1）

| VLM モデル | パラメータ | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | モデル別 VRAM 内訳 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Llama 4 Maverick (17B×128E)** | 400.0B | 212.50 | 422.50 | 842.50 | 217.00 | 427.00 | 847.00 | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **Llama 4 Scout (17B×16E)** | 109.0B | 59.73 | 116.95 | 231.40 | 64.22 | 121.45 | 235.90 | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **InternVL3 78B** | 78.0B | 44.45 | 85.40 | 167.30 | 51.95 | 92.90 | 174.80 | [/vram/internvl3-78b](https://cloudgpu.app/vram/internvl3-78b) |
| **Qwen2.5-VL 72B Instruct** | 73.4B | 42.04 | 80.57 | 157.64 | 49.54 | 88.07 | 165.14 | [/vram/qwen2-5-vl-72b](https://cloudgpu.app/vram/qwen2-5-vl-72b) |
| **LLaVA 1.6 34B** | 34.8B | 21.14 | 39.41 | 75.95 | 26.77 | 45.04 | 81.58 | [/vram/llava-1-6-34b](https://cloudgpu.app/vram/llava-1-6-34b) |
| **Qwen2.5-VL 32B Instruct** | 33.5B | 20.59 | 38.17 | 73.35 | 26.59 | 44.17 | 79.35 | [/vram/qwen2-5-vl-32b](https://cloudgpu.app/vram/qwen2-5-vl-32b) |
| **Gemma 3 27B IT** | 27.4B | 19.26 | 33.64 | 62.41 | 30.88 | 45.27 | 74.04 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Pixtral 12B** | 12.4B | 8.76 | 15.27 | 28.29 | 12.51 | 19.02 | 32.04 | [/vram/pixtral-12b](https://cloudgpu.app/vram/pixtral-12b) |
| **Gemma 3 12B** | 12.2B | 10.40 | 16.81 | 29.62 | 19.41 | 25.81 | 38.62 | [/vram/gemma-3-12b](https://cloudgpu.app/vram/gemma-3-12b) |
| **Qwen2.5-VL 7B Instruct** | 8.3B | 5.79 | 10.15 | 18.87 | 7.11 | 11.46 | 20.18 | [/vram/qwen2-5-vl-7b](https://cloudgpu.app/vram/qwen2-5-vl-7b) |
| **InternVL3 8B** | 8.1B | 5.69 | 9.94 | 18.45 | 7.00 | 11.25 | 19.76 | [/vram/internvl3-8b](https://cloudgpu.app/vram/internvl3-8b) |
| **Gemma 3 4B** | 4.3B | 4.32 | 6.58 | 11.09 | 7.51 | 9.77 | 14.28 | [/vram/gemma-3-4b](https://cloudgpu.app/vram/gemma-3-4b) |

*補足：画像エンコーダのアクティベーションや前処理バッファにより少量の追加メモリが発生します。vLLM / SGLang で複数画像や高解像度 OCR をバッチ処理する場合は、10〜15% の余裕を見るか 32K コンテキスト基準で選定してください。*

---

## 2. VLM の VRAM に関するよくある質問への直接回答

### Qwen2.5-VL 72B や InternVL3 78B に必要な VRAM は？
**直接回答：**
- **Qwen2.5-VL 72B Instruct（73.4B）：** **INT4** で **42.04 GB**（8K）〜 **49.54 GB**（32K）、**INT8/FP8** で **80.57〜88.07 GB**、**FP16** で **157.64〜165.14 GB** です。32K を単一 GPU で動かすには INT4 なら **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）、INT8/FP8 なら **141 GB H200** が適しています。
- **InternVL3 78B（78.0B）：** **INT4** で **44.45 GB**（8K）〜 **51.95 GB**（32K）、**INT8/FP8** で **85.40〜92.90 GB**、**FP16** で **167.30〜174.80 GB** です。

### 単一 24 GB（RTX 4090）・32 GB（RTX 5090）・48 GB（L40S）で動く VLM は？
**直接回答：**
- **24 GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** **Qwen2.5-VL 7B（20.18 GB）** と **InternVL3 8B（19.76 GB）** をフル精度 **32K FP16** で、**Pixtral 12B（19.02 GB）** を **32K INT8** で、**Qwen2.5-VL 32B（20.59 GB）** や **Gemma 3 27B IT（19.26 GB）** を **8K INT4** で実行できます。
- **32 GB（RTX 5090）：** **Qwen2.5-VL 32B（26.59 GB）**、**LLaVA 1.6 34B（26.77 GB）**、**Gemma 3 27B IT（30.88 GB）** のフル **32K INT4** が単一カードで動作します。
- **48 GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** **Qwen2.5-VL 32B（44.17 GB）**、**LLaVA 1.6 34B（45.04 GB）**、**Gemma 3 27B IT（45.27 GB）** の **32K INT8/FP8**、または **Qwen2.5-VL 72B（42.04 GB）** の **8K INT4** が動作します。

### Llama 4 Scout（109B）は単一 GPU で動きますか？
**直接回答：** はい。**Llama 4 Scout（109B MoE）** は **INT4** で **59.73 GB**（8K）〜 **64.22 GB**（32K）となり、単一 **80 GB GPU**（A100 80GB / H100）で動作します。**INT8/FP8**（116.95〜121.45 GB）は単一 **141 GB H200** に収まります。

---

## 3. CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
