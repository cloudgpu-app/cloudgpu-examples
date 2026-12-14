# データセンター大容量 GPU 選定ガイド：H100 (80GB) vs H200 (141GB) vs B200 (192GB)（2026）

[← データセット README に戻る（日本語）](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [テンソル並列 TP（日本語）](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ja.md) | [主要モデルVRAM比較（日本語）](./FLAGSHIP-LLM-VRAM-COMPARISON.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。70B–671B クラスのオープンウェイト LLM をデプロイする開発チーム向けに、**80 GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）**・**141 GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）**・**192 GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** の単一カードおよびマルチ GPU 収容力を比較しました。

以下の数値はすべて、当社の **100 モデルオープンウェイトデータセット**（`open_llm_vram_dataset.csv`）および **単一 GPU 適合サマリー**（`open_llm_vram_gpu_fit_summary.csv`、同時実行数 = 1）から直接抽出した再現可能な計算値（`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）です。

---

## 1. 100 モデル単一 GPU カバレッジ比較：80GB vs 141GB vs 192GB

| GPU ティア | INT4（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） |
|---|---|---|---|
| **80 GB (A100 / H100)** | 90 / 89 / 85 | 83 / 77 / 75 | 75 / 73 / 60 |
| **141 GB (H200)** | 91 / 91 / 90 | 89 / 88 / 88 | 77 / 77 / 77 |
| **192 GB (B200)** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** |

---

## 2. 各ティアが単一 GPU で直接解放する代表構成（テンソル並列不要）

- **80 GB（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：**
  - **Llama 3.3 70B** を **FP8 8K**（**77.63 GB**）または **INT4 128K**（**78.06 GB**）で単一 GPU 稼働可能。
  - **Gemma 3 27B** を **FP16 32K**（**74.04 GB**）または **INT4 128K**（**77.39 GB**）で単一 GPU 稼働可能。
- **141 GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：**
  - 80 GB と比較して **32K FP8 で +11 モデル**（`77 → 88`）、**128K FP16 で +17 モデル**（`60 → 77`）を追加解放。
  - **Llama 3.3 70B FP8 128K**（**115.13 GB**）および **Qwen3-235B-A22B INT4 32K**（**130.25 GB**）を **1× GPU** で稼働可能。
- **192 GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)）：**
  - 80 GB と比較して **128K FP16 で +22 モデル**（`60 → 82`）を追加解放。
  - **Llama 3.3 70B FP16 128K**（**189.26 GB**）および **Qwen3-235B-A22B INT4 128K**（**147.88 GB**）を **1× GPU** で稼働可能。
  - **DeepSeek-R1 671B** のマルチ GPU 枚数を半減：**2× B200** で INT4（32K 時 355.42 GB）、**4× B200** で FP8（32K 時 707.69 GB）を稼働可能。

---

## 3. データセンター GPU デプロイ計画

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **データセンター GPU ティア：** [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）により維持・更新されています。*
