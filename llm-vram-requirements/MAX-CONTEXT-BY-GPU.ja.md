# 単一 GPU 最大コンテキスト長と並列容量ガイド（24 GB – 192 GB GPU、2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./MAX-CONTEXT-BY-GPU.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。以下の数値はすべて公開データセット [`open_llm_vram_max_context_by_gpu.csv`](./open_llm_vram_max_context_by_gpu.csv)（`.jsonl` / `.parquet` 形式あり）から直接取得しており、公式 [CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と同一の計算式を用いています：

- **ベース VRAM（Base VRAM）** = `weights_gb + overhead_gb`（`weights_gb = params_b × bits / 8`、`overhead_gb = 1.0 + 0.05 × weights_gb`）。
- **残り KV 予算（Remaining KV Budget）** = `gpu_vram_gb − base_vram_gb`。
- **最大総 KV トークン数**（コンテキスト長 × 同時実行数）= `floor((remaining_gb × 1024³) / kv_bytes_per_token)`。

---

## 1. 単一 GPU 最大コンテキストトークン予算（FP16 KV Cache vs FP8 KV Cache）

> 表の数値は、モデル重みとランタイムオーバーヘッドを差し引いた後に単一 GPU に収まる **KV Cache 総トークン予算**（コンテキスト × 同時実行数）です。`0` は重み＋オーバーヘッドだけでその GPU の VRAM を超えることを意味します。

| モデル | 精度 | ベース VRAM (GB) | 24 GB (RTX 4090) FP16 KV | 32 GB (RTX 5090) FP16 KV | 48 GB (L40S) FP16 KV / FP8 KV | 80 GB (H100 / A100) FP16 KV / FP8 KV | 141 GB (H200) FP16 KV | 192 GB (B200) FP16 KV | モデル別 VRAM 詳細ページ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Llama 3.3 70B Instruct | INT4 (4-bit) | 38.06 | 0 | 0 | 32,571 / 65,142 | 137,428 / 274,857 | 337,313 | 504,430 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| Llama 3.3 70B Instruct | FP8/INT8 (8-bit) | 75.13 | 0 | 0 | 0 / 0 | 15,958 / 31,916 | 215,842 | 382,959 | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| Qwen3-32B | INT4 (4-bit) | 18.22 | 23,674 | 56,442 | 121,978 / 243,957 | 253,050 / 506,101 | 502,906 | 711,802 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| Qwen3-32B | FP8/INT8 (8-bit) | 35.44 | 0 | 0 | 51,445 / 102,891 | 182,517 / 365,035 | 432,373 | 641,269 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| Qwen3-32B | FP16/BF16 (16-bit) | 69.88 | 0 | 0 | 0 / 0 | 41,451 / 82,903 | 291,307 | 500,203 | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| Gemma 3 27B IT | INT4 (4-bit) | 15.39 | 18,202 | 35,114 | 68,939 / 137,879 | 136,589 / 273,179 | 265,547 | 373,364 | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| Mistral Small 3.1 24B | INT4 (4-bit) | 13.60 | 68,157 | 120,586 | 225,443 / 450,887 | 435,159 / 870,318 | 834,928 | 1,169,162 | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| Llama 3.1 8B Instruct | FP16/BF16 (16-bit) | 17.86 | 50,298 | 115,834 | 246,906 / 493,813 | 509,050 / 1,018,101 | 1,008,762 | 1,426,554 | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| gpt-oss-120b (MoE) | INT4 (4-bit) | 62.32 | 0 | 0 | 0 / 0 | 257,483 / 514,967 | 1,145,860 | 1,888,601 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| gpt-oss-120b (MoE) | FP8/INT8 (8-bit) | 123.64 | 0 | 0 | 0 / 0 | 0 / 0 | 252,823 | 995,564 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |

---

## 2. 長コンテキスト・並列実行に関するよくある質問への直接回答

### Llama 3.3 70B は単一 48 GB L40S と単一 80 GB H100 で最大何トークンまで処理できますか？
- **単一 48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)（INT4）：** ベース VRAM は **38.06 GB**、残り `9.94 GB` が KV Cache に使えます。FP16 KV（`327,680` バイト/トークン）では最大 **32,571 トークン**（32,768 にわずかに不足）。**FP8 KV Cache** を有効化すると **65,142 トークン**（32K×2 並列）まで倍増します。
- **単一 80 GB [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)（INT4）：** 残り `41.94 GB` で、FP16 KV 最大 **137,428 トークン**（128K 単一リクエスト対応）、FP8 KV 最大 **274,857 トークン**（32K×8 並列相当）。
- **FP8/INT8 重み：** ベース VRAM が **75.13 GB** のため、単一 80 GB では **15,958 トークン**（FP16 KV）または **31,916 トークン**（FP8 KV）が上限です。長コンテキストでは単一 141 GB H200（**215,842 トークン** FP16 KV）または 2× 80 GB を推奨します。

### Qwen3-32B（INT4）は 24 GB RTX 4090 で 32K コンテキストを動かせますか？
- **FP16 KV では不可：** ベース VRAM が **18.22 GB** で、24 GB [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) 上の残りは `5.78 GB`、FP16 KV 上限は **23,674 トークン**です。
- **2 つの解決策：** 24 GB GPU で **FP8 KV Cache** を有効化する（上限 **47,349 トークン**）、または 32 GB RTX 5090（FP16 KV **56,442 トークン**）や 48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)（FP16 KV **121,978 トークン**）へ移行します。

### gpt-oss-120b（INT4）は単一 80 GB H100 と単一 141 GB H200 で 32K リクエストを何並列処理できますか？
- `gpt-oss-120b` は KV Cache がコンパクト（FP16 KV で `73,728` バイト/トークン）で、INT4 ベース VRAM が `62.32 GB` のため：
  - **1× 80 GB H100：** FP16 KV **257,483 トークン**（32K 約 7 並列）、FP8 KV **514,967 トークン**（32K 約 15 並列）。
  - **1× 141 GB H200：** FP16 KV **1,145,860 トークン**（32K 約 34 並列）。
  - **1× 192 GB B200：** FP16 KV **1,888,601 トークン**（32K 約 57 並列）。

---

## 3. CloudGPU での GPU 構成と料金体系

CloudGPU は **分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）** です。最新の料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイムの GPU 在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
