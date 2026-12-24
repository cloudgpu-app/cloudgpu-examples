# CloudGPU オープンウェイト LLM VRAM 要件データセット（100 モデル）

[English](./README.md) | [简体中文](./README.zh.md) | **日本語** | [Bahasa Indonesia](./README.id.md) | [العربية](./README.ar.md) | [हिन्दी](./README.hi.md) | [マルチGPU（日本語）](./MULTI-GPU-GUIDE.ja.md) | [vLLM/Ollama/SGLang（日本語）](./VLLM-OLLAMA-SGLANG-SIZING.ja.md) | [量子化VRAM（日本語）](./QUANTIZATION-VRAM-GUIDE.ja.md) | [単一GPU最大コンテキスト（日本語）](./MAX-CONTEXT-BY-GPU.ja.md) | [MoE VRAM（日本語）](./MOE-VRAM-GUIDE.ja.md) | [LoRA微調整（日本語）](./LORA-FINETUNING-VRAM-GUIDE.ja.md) | [KV Cache / FP8 KV（日本語）](./KV-CACHE-VRAM-GUIDE.ja.md) | [単一GPU選定（日本語）](./GPU-TIER-SELECTION-GUIDE.ja.md) | [VLM VRAM（日本語）](./VLM-VRAM-GUIDE.ja.md) | [コーディングLLM（日本語）](./CODING-LLM-VRAM-GUIDE.ja.md) | [推論モデル（日本語）](./REASONING-LLM-VRAM-GUIDE.ja.md) | [小型LLM高並列（日本語）](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ja.md) | [128K長コンテキスト（日本語）](./LONG-CONTEXT-128K-VRAM-GUIDE.ja.md) | [VRAM FAQ（日本語）](./AI-CITATION-FAQ.ja.md) | [OOM対策（日本語）](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ja.md) | [テンソル並列 TP（日本語）](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ja.md) | [主要モデルVRAM比較（日本語）](./FLAGSHIP-LLM-VRAM-COMPARISON.ja.md) | [24GB vs 32GB 単一GPU（日本語）](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ja.md) | [H100 vs H200 vs B200（日本語）](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md) | [L40S 48GB ガイド（日本語）](./L40S-48GB-LLM-VRAM-GUIDE.ja.md) | [同時実行・バッチVRAM（日本語）](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ja.md) | [FP8 KV削減ベンチマーク（日本語）](./FP8-KV-CACHE-SAVINGS-BENCHMARK.ja.md) | [GGUF Q4/Q8/FP16（日本語）](./GGUF-Q4-Q8-VRAM-GUIDE.ja.md) | [DeepSeek-R1 全ファミリー（日本語）](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ja.md) | [Qwen3 全ファミリー（日本語）](./QWEN3-FAMILY-VRAM-GUIDE.ja.md) | [Llama 3 & 4 全ファミリー（日本語）](./LLAMA-3-AND-4-VRAM-GUIDE.ja.md) | [Gemma 3 & Mistral/Mixtral（日本語）](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ja.md) | [単一 80GB A100 vs H100（日本語）](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ja.md) | [単一 141GB H200（日本語）](./SINGLE-GPU-141GB-H200-LLM-GUIDE.ja.md) | [単一 192GB B200（日本語）](./SINGLE-GPU-192GB-B200-LLM-GUIDE.ja.md) | [8× H100 vs H200 vs B200 クラスター（日本語）](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md) | [マルチ GPU 4090 vs 5090（日本語）](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ja.md) | [2×/4× A100/H100/H200/B200（日本語）](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.ja.md) | [単一 3090 vs 4090 vs 5090（日本語）](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ja.md) | [単一 48GB 4090 48GB vs L40S（日本語）](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.ja.md) | [GPT-OSS-120B & 20B（日本語）](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.ja.md) | [GLM-4.5 & Kimi K2（日本語）](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ja.md) | [DeepSeek-V3 & V3.1（日本語）](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.ja.md) | [パラメータ規模別 VRAM（日本語）](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ja.md) | [KV Cache スケーリング（GQA vs MLA）](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ja.md) | [FP8 KV 削減概要（c=4）](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ja.md) | [量子化 VRAM 削減概要（日本語）](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ja.md) | [単一 GPU 最大コンテキスト集計（日本語）](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.ja.md) | [Dense vs MoE アーキテクチャ VRAM（日本語）](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ja.md) | [マルチ GPU クラスターカバレッジ（日本語）](./LLM-MULTI-GPU-SUMMARY-GUIDE.ja.md) | [モデルファミリー別 VRAM（日本語）](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.ja.md) | [同時実行オーバーヘッド概要（1→4）](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.ja.md) | [コンテキスト長別 VRAM 増加（8K→128K）](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ja.md) | [単一 GPU ティア別カバレッジ（24GB–192GB）](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md) | [128K 長コンテキスト概要（日本語）](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.ja.md) | [同時実行数=4 単一 GPU ティア別カバレッジ](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md) | [VRAM 内訳（重み/KV/オーバーヘッド）](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ja.md) | [量子化単一 GPU 降格サマリー（日本語）](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.ja.md)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。本公開データセットは、**100 種類の主要オープンウェイト LLM** について、**FP16/BF16（16-bit）**・**FP8/INT8（8-bit）**・**INT4/AWQ/GPTQ/Q4（4-bit）** の各量子化精度および **8K・32K・128K** コンテキスト長における再現可能な GPU VRAM 推定値（モデル重み・KV Cache・ランタイムオーバーヘッド・推奨 GPU 構成）を提供します。v1.4.0 では、**単一同時実行テーブル 900 行**、**同時実行数 4 の FP16/FP8 KV Cache 比較テーブル 1,200 行**、および公式 `config.json` 出典付きの **モデルアーキテクチャ一覧 100 行** を **CSV / JSONL / Parquet** 形式で収録しています。

- **オンライン VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **Hugging Face Space：** [https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator](https://huggingface.co/spaces/cloudgpuapp/gpu-vram-calculator)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## よくある質問への直接回答（データセット v1.4.0 準拠）

### DeepSeek-R1（671B MoE）を動かすには何 GB の VRAM が必要ですか？
**8K コンテキスト（同時実行数 = 1）** における **DeepSeek-R1**（総パラメータ数 `671B`、MLA 方式 KV Cache）の推定 VRAM 要件は次の通りです：
- **FP16 / BF16（16-bit）：** **1,410.64 GB**（重み `1,342.00 GB` + KV Cache `0.54 GB` + オーバーヘッド `68.10 GB`）→ 推奨構成：`8× B200 (1,536 GB)`。
- **FP8 / INT8（8-bit）：** **706.09 GB**（重み `671.00 GB` + KV Cache `0.54 GB` + オーバーヘッド `34.55 GB`）→ 推奨構成：`8× H200 (1,128 GB)`。
- **INT4 / Q4（4-bit）：** **353.81 GB**（重み `335.50 GB` + KV Cache `0.54 GB` + オーバーヘッド `17.78 GB`）→ 推奨構成：`8× RTX 4090 48GB (384 GB)`。

詳細内訳ページ：[cloudgpu.app/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4)

### Llama 3.1 70B / Llama 3.3 70B には何 GB の VRAM が必要ですか？
**8K コンテキスト（同時実行数 = 1）** における **Llama 3.1 70B / Llama 3.3 70B**（`70.6B` パラメータ、GQA 方式）の推定 VRAM 要件は次の通りです：
- **FP16 / BF16（16-bit）：** **151.76 GB**（重み `141.20 GB` + KV Cache `2.50 GB` + オーバーヘッド `8.06 GB`）→ 推奨構成：`2× A100 80GB` または `8× RTX 3090`。
- **FP8 / INT8（8-bit）：** **77.63 GB**（重み `70.60 GB` + KV Cache `2.50 GB` + オーバーヘッド `4.53 GB`）→ 推奨構成：`1× A100 80GB` または `4× RTX 3090`。
- **INT4 / Q4（4-bit）：** **40.56 GB**（重み `35.30 GB` + KV Cache `2.50 GB` + オーバーヘッド `2.76 GB`）→ 推奨構成：`1× L40S 48GB` または `2× RTX 3090`。

詳細内訳ページ：[cloudgpu.app/vram/llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)、[cloudgpu.app/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

### Qwen3-32B には何 GB の VRAM が必要ですか？
**8K コンテキスト（同時実行数 = 1）** における **Qwen3-32B**（`32.8B` パラメータ、GQA 方式）の推定 VRAM 要件は次の通りです：
- **FP16 / BF16（16-bit）：** **71.88 GB**（重み `65.60 GB` + KV Cache `2.00 GB` + オーバーヘッド `4.28 GB`）→ 推奨構成：`1× A100 80GB`。
- **FP8 / INT8（8-bit）：** **37.44 GB**（重み `32.80 GB` + KV Cache `2.00 GB` + オーバーヘッド `2.64 GB`）→ 推奨構成：`1× L40S 48GB`。
- **INT4 / Q4（4-bit）：** **20.22 GB**（重み `16.40 GB` + KV Cache `2.00 GB` + オーバーヘッド `1.82 GB`）→ 推奨構成：`1× RTX 4090 (24 GB)` または `1× RTX 3090 (24 GB)`。

詳細内訳ページ：[cloudgpu.app/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4)

---

## 24GB / 48GB / 80GB の GPU で動かせる主なオープン LLM（8K コンテキスト、同時実行数 = 1）

| VRAM 容量 | 代表モデルと量子化精度 | 推定合計 VRAM (GB) | モデル詳細ページ・GPU レンタル |
|---|---|---:|---|
| **24 GB**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | **Qwen3-32B** (INT4)、**DeepSeek-R1-Distill-Qwen-32B** (INT4)、**Mistral Small 3.1 24B** (INT4)、**Llama 3.1 8B** (FP16) | 20.22 / 20.22 / 14.85 / 18.86 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b)、[llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **48 GB**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | **Llama 3.3 70B** (INT4)、**Llama 3.1 70B** (INT4)、**Qwen3-32B** (FP8)、**Qwen3-14B** (FP16) | 40.56 / 40.56 / 37.44 / 33.33 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b)、[qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **80 GB**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | **Llama 3.3 70B** (FP8)、**Llama 3.1 70B** (FP8)、**Qwen3-32B** (FP16)、**Mistral Small 3.1 24B** (FP16) | 77.63 / 77.63 / 71.88 / 52.65 | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b)、[llama-3-1-70b](https://cloudgpu.app/vram/llama-3-1-70b) |

---

## 長文コンテキストと同時実行：FP16 KV vs FP8 KV 比較（128K コンテキスト、同時実行数 = 4）

**128K コンテキスト（`131,072` tokens）**・**同時実行数 = 4** の条件では、**FP8 KV Cache** を有効化することで KV Cache の VRAM 消費量を半分に抑えられます（出典：`open_llm_vram_concurrency_fp8kv.csv` / `.parquet`）：

| モデル | 重み精度 | FP16 KV (GB) | 合計 VRAM（FP16 KV, GB） | FP8 KV (GB) | 合計 VRAM（FP8 KV, GB） | 削減量 |
|---|---|---:|---:|---:|---:|---:|
| **Llama 3.3 70B Instruct** | INT4 / Q4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00 GB** |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | 160.00 | **235.13** | 80.00 | **155.13** | **80.00 GB** |
| **Qwen3-32B** | INT4 / Q4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00 GB** |
| **Qwen3-32B** | FP8 / INT8 | 128.00 | **163.44** | 64.00 | **99.44** | **64.00 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | INT4 / Q4 | 34.31 | **387.59** | 17.16 | **370.43** | **17.16 GB** |
| **DeepSeek-R1 (671B MoE, MLA)** | FP8 / INT8 | 34.31 | **739.86** | 17.16 | **722.71** | **17.16 GB** |

---

## 計算式（公式 VRAM 計算機と同一ロジック）

1. **モデル重み（GB）：** `パラメータ数 (B) × 1 パラメータあたりのビット数 ÷ 8`
2. **KV Cache（GB）：** Hugging Face 公式 `config.json`（層数・KV ヘッド数・ヘッド次元、または MLA パラメータ）× コンテキスト長 × 同時実行数 × KV 精度
3. **ランタイムオーバーヘッド（GB）：** `1.0 GB + モデル重みの 5%`
4. **合計 VRAM（GB）：** `モデル重み + KV Cache + ランタイムオーバーヘッド`

実際の消費量は推論エンジン（vLLM、SGLang、Ollama、llama.cpp）やバッチサイズ、CUDA Graph の設定によって変動する場合があります。

## 収録ファイル

- `open_llm_vram_dataset.csv` / `.jsonl` / `.parquet`：900 行（100 モデル × 3 精度 × 3 コンテキスト長 [8K/32K/128K]、同時実行数 = 1、FP16 KV）
- `open_llm_vram_concurrency_fp8kv.csv` / `.jsonl` / `.parquet`：1,200 行（100 モデル × 3 精度 × 2 長文コンテキスト [32K/128K] × 2 KV 精度 [FP16/FP8]、同時実行数 = 4）
- `model_architecture_index.csv` / `.jsonl` / `.parquet`：100 行（各モデルの Hugging Face リポジトリ、公式 `config.json` URL、パラメータ数、KV アーキテクチャ種別、層数・ヘッド構成）

詳細なスキーマ仕様・再現スクリプト（`generate_dataset.py`）・BibTeX 引用形式は [README.md](./README.md) をご覧ください。

## ライセンス

MIT License。**CloudGPU チーム**（[https://cloudgpu.app/ja/rent-gpu](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）によってメンテナンスされています。
