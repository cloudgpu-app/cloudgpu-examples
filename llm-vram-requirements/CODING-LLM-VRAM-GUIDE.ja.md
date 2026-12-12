# コーディング LLM VRAM ガイド：Qwen3-Coder・Qwen2.5-Coder・Devstral・Codestral・DeepSeek-Coder（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./CODING-LLM-VRAM-GUIDE.md) | [简体中文](./CODING-LLM-VRAM-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。リポジトリ単位のコード補完や複数ファイルのリファクタリング、エージェント型コーディングツールでは **32K〜128K トークン** の長コンテキストが一般的です。8K 基準だけで GPU を選ぶと、コードベースを読み込んだ瞬間に OOM が発生しやすくなります。

以下の数値はすべて公開の **100 モデル オープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式（`合計 VRAM = 重み + KV Cache + 1 GB + 重みの 5%`）です。

---

## 1. オープンウェイト コーディング LLM 10 種の 8K / 32K / 128K VRAM 要件（同時実行数 = 1）

| コーディングモデル | パラメータ | 8K INT4 (GB) | 8K INT8 (GB) | 8K FP16 (GB) | 32K INT4 (GB) | 32K INT8 (GB) | 128K INT4 (GB) | モデル別 VRAM 内訳 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Qwen3-Coder-480B-A35B (MoE)** | 480.0B | 254.94 | 506.94 | 1010.94 | 260.75 | 512.75 | 284.00 | [/vram/qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b) |
| **CodeLlama 34B** | 33.7B | 20.19 | 37.89 | 73.27 | 24.69 | 42.39 | 42.69 | [/vram/codellama-34b](https://cloudgpu.app/vram/codellama-34b) |
| **Qwen2.5-Coder-32B-Instruct** | 32.8B | 20.22 | 37.44 | 71.88 | 26.22 | 43.44 | 50.22 | [/vram/qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b) |
| **Qwen3-Coder-30B-A3B (MoE)** | 30.5B | 17.76 | 33.77 | 65.80 | 20.01 | 36.02 | 29.01 | [/vram/qwen3-coder-30b-a3b](https://cloudgpu.app/vram/qwen3-coder-30b-a3b) |
| **Devstral Small 24B** | 24.0B | 14.85 | 27.45 | 52.65 | 18.60 | 31.20 | 33.60 | [/vram/devstral-small-24b](https://cloudgpu.app/vram/devstral-small-24b) |
| **Codestral 22B v0.1** | 22.2B | 14.40 | 26.06 | 49.37 | 19.66 | 31.31 | 40.66 | [/vram/codestral-22b](https://cloudgpu.app/vram/codestral-22b) |
| **StarCoder2 15B** | 15.95B | 10.00 | 18.37 | 35.12 | 11.87 | 20.25 | 19.37 | [/vram/starcoder2-15b](https://cloudgpu.app/vram/starcoder2-15b) |
| **DeepSeek Coder V2 Lite (16B MoE)** | 15.7B | 9.48 | 17.72 | 34.21 | 10.19 | 18.43 | 13.04 | [/vram/deepseek-coder-v2-lite](https://cloudgpu.app/vram/deepseek-coder-v2-lite) |
| **Qwen 2.5 Coder 14B Instruct** | 14.7B | 10.22 | 17.93 | 33.37 | 14.72 | 22.43 | 32.72 | [/vram/qwen2-5-coder-14b](https://cloudgpu.app/vram/qwen2-5-coder-14b) |
| **Qwen 2.5 Coder 7B Instruct** | 7.6B | 5.43 | 9.42 | 17.40 | 6.74 | 10.73 | 11.99 | [/vram/qwen2-5-coder-7b](https://cloudgpu.app/vram/qwen2-5-coder-7b) |

---

## 2. コーディング LLM に関するよくある質問への直接回答

### Qwen2.5-Coder-32B と Qwen3-Coder-30B-A3B にはどの GPU を選ぶべきですか？
**直接回答：**
- **Qwen3-Coder-30B-A3B（MoE）：** **32K INT4** は **20.01 GB**（単一 **24 GB [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)** で動作）、**128K INT4** は **29.01 GB**（単一 **32 GB RTX 5090** で動作）、**32K INT8** は **36.02 GB**（単一 **48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)** で動作）です。
- **Qwen2.5-Coder-32B-Instruct：** **8K INT4** は **20.22 GB**（24 GB GPU）、**32K INT4** は **26.22 GB**（32 GB RTX 5090 または 48 GB L40S）、**32K INT8** は **43.44 GB**（48 GB L40S）、**128K INT4** は **50.22 GB**（80 GB [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。

### 単一 24 GB GPU（RTX 4090）で 128K コンテキストが動くコーディングモデルは？
**直接回答：** 100 モデルデータセットのうち、**128K INT4（同時実行数 = 1）** で単一 24 GB GPU に収まるコーディングモデルは 3 種です：
- **Qwen 2.5 Coder 7B Instruct：** **11.99 GB**
- **DeepSeek Coder V2 Lite（16B MoE、MLA）：** **13.04 GB**（MLA により 128K KV Cache を約 3.5 GB に圧縮）
- **StarCoder2 15B：** **19.37 GB**

**32K コンテキスト（INT4）** であれば、**Devstral Small 24B（18.60 GB）**、**Codestral 22B（19.66 GB）**、**Qwen3-Coder-30B-A3B（20.01 GB）** も 24 GB GPU 1 枚で動作します。

### Qwen3-Coder-480B-A35B（MoE）に必要な GPU 構成は？
**直接回答：** **INT4** では **254.94 GB**（8K）〜 **284.00 GB**（128K）となり、**4× H100（320 GB）**、**2× B200（384 GB）**、または **8× RTX 4090 48GB（384 GB）** に収まります。**INT8/FP8** は **506.94〜512.75 GB** のため **8× A100/H100 80GB** または **4× H200** が必要です。

---

## 3. CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
