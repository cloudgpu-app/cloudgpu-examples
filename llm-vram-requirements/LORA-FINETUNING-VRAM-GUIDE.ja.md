# LoRA・QLoRA ファインチューニング VRAM ガイド：24 GB / 48 GB / 80 GB GPU 選定（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./LORA-FINETUNING-VRAM-GUIDE.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。オープンウェイト LLM のファインチューニングは、推論時よりも多くの GPU VRAM を消費します。ベースモデルの重みに加え、**勾配（Gradients）・オプティマイザ状態（Optimizer States）・順伝播の活性化（Activations）**を保持する必要があるためです。

**実用的な見積もりルール：**
- **QLoRA（4-bit NF4 ベース重み + BF16 LoRA アダプタ、勾配チェックポイント有効）：** ベース重みはデータセットの **INT4/Q4** 列（`パラメータ数 × 4 ÷ 8`）に一致し、そこに学習可能なアダプタ重み・勾配・オプティマイザ状態と活性化メモリが加わります。`2K–4K` シーケンス長（micro-batch = 1–2）では、**4-bit 重みの約 1.4×〜1.8× + 4〜6 GB** が目安です。
- **LoRA（BF16/FP16 ベース重み + BF16 LoRA アダプタ、勾配チェックポイント有効）：** ベース重みは **FP16/BF16** 列（`パラメータ数 × 16 ÷ 8`）に一致し、**16-bit 重みの約 1.2×〜1.4× + 4〜8 GB** が目安です。
- **フルパラメータ BF16 ファインチューニング（AdamW）：** 重み・勾配・FP32 マスター重み・オプティマイザ状態で **1 パラメータあたり約 16〜18 バイト**（BF16 重みの約 **8×〜9×**）が活性化メモリ以前に必要となり、マルチ GPU ノードが必須になります。

以下のベース重み数値はすべて公開 **100 モデルデータセット**（`open_llm_vram_dataset.csv`）から直接取得しています。

---

## 1. 主要ファインチューニングモデル 8 選：QLoRA vs LoRA GPU 選定表

| モデル | パラメータ数 | 4-bit 重み (データセット) | 16-bit 重み (データセット) | 一般的な単一 GPU 構成：QLoRA (4-bit, 勾配チェックポイント) | 一般的な構成：LoRA (BF16, 勾配チェックポイント) | モデル別 VRAM 詳細ページ |
|---|---:|---:|---:|---|---|---|
| **Llama 3.1 8B** | 8.03B | 4.01 GB | 16.06 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-8B** | 8.20B | 4.10 GB | 16.40 GB | 1× RTX 4090 (24 GB) | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | [/vram/qwen3-8b](https://cloudgpu.app/vram/qwen3-8b) |
| **Qwen3-14B** | 14.80B | 7.40 GB | 29.60 GB | 1× RTX 4090 (24 GB) | 1× L40S (48 GB) | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Mistral Small 3.1 24B** | 24.00B | 12.00 GB | 48.00 GB | 1× RTX 4090 (24 GB) / RTX 5090 (32 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/mistral-small-3-1-24b](https://cloudgpu.app/vram/mistral-small-3-1-24b) |
| **Gemma 3 27B** | 27.40B | 13.70 GB | 54.80 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b) |
| **Qwen3-32B** | 32.80B | 16.40 GB | 65.60 GB | 1× RTX 5090 (32 GB) / L40S (48 GB) | 1× A100 80GB / H100 (80 GB) | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | 70.60B | 35.30 GB | 141.20 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen2.5-72B** | 72.70B | 36.35 GB | 145.40 GB | 1× L40S (48 GB) / A100 80GB | 2× H100 (160 GB) / 2× H200 (282 GB) | [/vram/qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b) |

*注：実際の学習 VRAM はシーケンス長、micro-batch サイズ、LoRA ランク（`r`）、対象モジュール、オプティマイザ（paged AdamW 8-bit か標準 AdamW か）、および FlashAttention-2 と勾配チェックポイントの有無によって変動します。*

---

## 2. ファインチューニング VRAM に関するよくある質問への直接回答

### 単一 48 GB または 80 GB GPU で Llama 3.3 70B をファインチューニングできますか？
**はい、QLoRA（4-bit NF4 + 勾配チェックポイント + paged 8-bit AdamW）で可能です：**
- **4-bit ベース重み：** `35.30 GB`（`70.6B × 4 ÷ 8`）。
- **単一 48 GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** 短〜中程度のシーケンス長（`1K–2K` トークン、micro-batch = 1）に収まりますが、余裕は約 `12.7 GB` とタイトです。
- **単一 80 GB（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：** `4K–8K` シーケンス長や大きめの micro-batch でも OOM を避けやすく推奨されます。
- **BF16 LoRA：** 16-bit ベース重みだけで `141.20 GB` のため、**2× 80 GB**（FSDP / DeepSpeed ZeRO-3）または **2× H200（282 GB）** が必要です。

### Qwen3-32B の LoRA / QLoRA ファインチューニングにはどの GPU が必要ですか？
- **QLoRA（4-bit）：** ベース重みは `16.40 GB` であり、単一 **32 GB RTX 5090** または **48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** で 4K コンテキストに十分な余裕を確保できます。
- **BF16 LoRA（16-bit）：** ベース重みは `65.60 GB` で、単一 **80 GB（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** 上に約 `14.4 GB` の余白が残り、勾配チェックポイント併用で中程度のシーケンス長に対応できます。

### 8B モデル（Llama 3.1 8B / Qwen3-8B）の QLoRA には何 GB の VRAM が必要ですか？
- **QLoRA（4-bit）：** ベース重みは `4.01–4.10 GB` で、活性化とオプティマイザを含めても **12–16 GB** 未満に収まり、単一 **24 GB [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** で余裕を持って実行できます。
- **BF16 LoRA（16-bit）：** ベース重みは `16.06–16.40 GB` で、勾配チェックポイント有効なら単一 **24 GB RTX 4090** で `2K–4K` シーケンスに対応でき、長尺では 32 GB RTX 5090 が適しています。

---

## 3. CloudGPU での GPU 構成と料金体系

CloudGPU は **分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）** です。ファインチューニング向け GPU は [/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=dataset&utm_medium=github&utm_campaign=v4)、最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
