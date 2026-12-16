# 単一 GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM ガイド：8B–32B サイジング（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [マルチ GPU 4090 vs 5090 ガイド](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ja.md) | [単一 GPU 適合マトリクス CSV](./open_llm_vram_single_gpu_fit_matrix.csv)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**RTX 3090** と **RTX 4090** はいずれも **24 GB VRAM** を備えていますが、**RTX 5090** は **32 GB VRAM** へと強化されています。この追加の **8 GB** により、INT4・32K コンテキストでさらに **+15 個のオープンウェイト LLM**（**Qwen3-32B**、**DeepSeek-R1-Distill-Qwen-32B**、**Gemma 3 27B IT** など）が単一 GPU で実行可能になります。

以下の数値はすべて当社の **100 モデル・オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV キャッシュ + 1.0 GB + 重み × 5%`）から直接算出しています。

---

## 1. 100 個のオープンウェイト LLM のうち 24GB vs 32GB 単一 GPU に収まるモデル数

| 単一 GPU クラス（VRAM） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 主な容量マイルストーン |
|---|---|---|---|---|
| **1× RTX 3090 / RTX 4090（24 GB）** | **76 / 61 / 36** | **54 / 49 / 27** | **38 / 35 / 17** | 32B INT4 **8K**（`20.22 GB`）と 14B FP8 **32K**（`21.54 GB`）に対応 |
| **1× RTX 5090（32 GB）** | **77 / 76 / 45** | **59 / 58 / 39** | **42 / 38 / 26** | **32B・27B INT4 32K**（`26.22–30.88 GB`、24GB 比 **+15 モデル**）を解放 |

---

## 2. 主要 8B–32B モデルの 24GB（3090/4090）vs 32GB（5090）VRAM 比較

| モデル | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 単一 GPU 適合サマリー | モデル専用 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B Instruct** | **6.22** | **9.22** | **10.43** | **13.43** | **18.86** | 24 GB（3090/4090）で FP16 8K・FP8 32K に対応 | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | **17.79** | **21.54** | 33.33 | 24 GB（3090/4090）で FP8 32K に対応 | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | 24 GB（3090/4090）で INT4 32K に対応 | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B IT** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24 GB は 8K まで；**32K は 32 GB（RTX 5090）が必要** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24 GB は 8K まで；**32K は 32 GB（RTX 5090）が必要** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24 GB は 8K まで；**32K は 32 GB（RTX 5090）が必要** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. GPU レンタル・計算機リンク

- **RTX 3090 24GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **RTX 4090 24GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **RTX 5090 32GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄で即座に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
