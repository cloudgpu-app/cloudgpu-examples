# 推論モデル（Reasoning LLM）VRAM ガイド：DeepSeek-R1・QwQ-32B・Qwen3・GPT-OSS・Phi-4 Reasoning（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./REASONING-LLM-VRAM-GUIDE.md) | [简体中文](./REASONING-LLM-VRAM-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。推論モデル（Reasoning LLM）は最終回答の前に長い思考過程（`<think>`）を生成するため、1 回の応答だけで **8K〜32K+ トークン** を消費することがあります。生成中の思考トークンは KV Cache に保持されるため、OOM を防ぐには **32K / 128K コンテキスト** 基準での VRAM 設計が不可欠です。

以下の数値はすべて公開の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式（`合計 VRAM = 重み + KV Cache + 1 GB + 重みの 5%`）です。

---

## 1. オープンウェイト推論モデル 12 種の 32K / 128K VRAM 要件（同時実行数 = 1）

| 推論モデル | パラメータ | 32K INT4 (GB) | 32K INT8 (GB) | 32K FP16 (GB) | 128K INT4 (GB) | 128K INT8 (GB) | モデル別 VRAM 内訳 |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 / R1-0528 (MoE)** | 671.0B | 355.42 | 707.69 | 1412.24 | 361.85 | 714.13 | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | 130.25 | 253.62 | 500.38 | 147.88 | 271.25 | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | 64.57 | 125.89 | 248.53 | 71.32 | 132.64 | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **DeepSeek-R1-Distill-Llama-70B** | 70.6B | 48.06 | 85.13 | 159.26 | 78.06 | 115.13 | [/vram/deepseek-r1-distill-llama-70b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-70b) |
| **QwQ-32B / R1-Distill-Qwen-32B** | 32.8B | 26.22 | 43.44 | 77.88 | 50.22 | 67.44 | [/vram/qwq-32b](https://cloudgpu.app/vram/qwq-32b) · [/vram/deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | 20.01 | 36.02 | 68.05 | 29.01 | 45.02 | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **Magistral Small 24B** | 24.0B | 18.60 | 31.20 | 56.40 | 33.60 | 46.20 | [/vram/magistral-small-24b](https://cloudgpu.app/vram/magistral-small-24b) |
| **gpt-oss-20b (MoE)** | 21.0B | 13.53 | 24.55 | 46.60 | 18.02 | 29.05 | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |
| **DeepSeek-R1-Distill-Qwen-14B** | 14.8B | 14.77 | 22.54 | 38.08 | 32.77 | 40.54 | [/vram/deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b) |
| **Phi-4 Reasoning (14B)** | 14.66B | 14.95 | 22.64 | 38.04 | 33.70 | 41.39 | [/vram/phi-4-reasoning](https://cloudgpu.app/vram/phi-4-reasoning) |
| **DeepSeek-R1-Distill-Llama-8B** | 8.0B | 9.20 | 13.40 | 21.80 | 21.20 | 25.40 | [/vram/deepseek-r1-distill-llama-8b](https://cloudgpu.app/vram/deepseek-r1-distill-llama-8b) |
| **DeepSeek-R1-Distill-Qwen-7B** | 7.6B | 6.74 | 10.73 | 18.71 | 11.99 | 15.98 | [/vram/deepseek-r1-distill-qwen-7b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-7b) |

---

## 2. 推論モデルに関するよくある質問への直接回答

### QwQ-32B や DeepSeek-R1-Distill-Qwen-32B に必要な VRAM は？
**直接回答：** いずれも 32.8B Qwen2.5 アーキテクチャです。**32K コンテキスト** では **INT4 が 26.22 GB**（単一 32 GB RTX 5090 または 48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）、**INT8/FP8 が 43.44 GB**（48 GB L40S）、**FP16 が 77.88 GB**（80 GB [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。**128K コンテキスト** でも INT4（50.22 GB）と INT8/FP8（67.44 GB）は単一 **80 GB GPU** に収まります。

### 単一 24 GB GPU（RTX 4090）で動く推論モデルは？
**直接回答：**
- **32K コンテキスト（INT4、同時実行数 = 1）：** **Qwen3-30B-A3B**（20.01 GB）、**Magistral Small 24B**（18.60 GB）、**Phi-4 Reasoning 14B**（14.95 GB）、**DeepSeek-R1-Distill-Qwen-14B**（14.77 GB）、**gpt-oss-20b**（13.53 GB）が単一 [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) で動作します。
- **128K コンテキスト（INT4、同時実行数 = 1）：** **gpt-oss-20b**（18.02 GB）、**DeepSeek-R1-Distill-Llama-8B**（21.20 GB）、**DeepSeek-R1-Distill-Qwen-7B**（11.99 GB）が単一 24 GB GPU に収まります。

### DeepSeek-R1（671B）は 32K から 128K に伸ばしても VRAM がほとんど増えないのはなぜ？
**直接回答：** DeepSeek-R1 は **MLA（Multi-head Latent Attention）** で KV Cache を圧縮（`kv_lora_rank = 512`、`qk_rope_head_dim = 64`）しているためです。同時実行数 = 1 で **32K → 128K** に拡張しても増加分はわずか **+6.43 GB**（INT4 で **355.42 GB → 361.85 GB**）に留まります。一方、GQA の **DeepSeek-R1-Distill-Llama-70B** は同じ拡張で **+30.00 GB**（**48.06 GB → 78.06 GB**）増加します。

---

## 3. CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
