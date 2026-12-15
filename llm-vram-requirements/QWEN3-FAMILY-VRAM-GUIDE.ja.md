# Qwen3 全ファミリー VRAM・GPU デプロイガイド（Dense 0.6B–32B・MoE 30B–480B、2026）

[← 日本語 README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [MoE VRAM ガイド](./MOE-VRAM-GUIDE.ja.md) | [コーディング LLM VRAM ガイド](./CODING-LLM-VRAM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**Qwen3** ファミリーは **Dense モデル（0.6B–32B）** と **Mixture-of-Experts（MoE）モデル**（`Qwen3-30B-A3B`、`Qwen3-235B-A22B`、`Qwen3-Coder-480B-A35B`）で構成されています。MoE モデルも推論時にはアクティブパラメータだけでなく**全パラメータを VRAM に読み込む**必要があるため、総パラメータ数に基づいて GPU を選定します。

以下の数値はすべて当社の **100 モデルオープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）に基づいています。

---

## 1. Qwen3 Dense・MoE VRAM マトリクス（8K・32K コンテキスト）

| モデル | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | FP16 8K (GB) | 推奨 GPU 構成 | 専用 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | **4.22** | **7.60** | 6.33 | 9.70 | 10.53 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-4b](https://cloudgpu.app/vram/qwen3-4b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | 33.77 | 36.02 | 65.80 | 1× 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 1× 48GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B (Dense)** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 1× 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 1× 48GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | **125.84** | **130.25** | **249.22** | **253.62** | 495.97 | 1× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 2× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8）/ 2× 192GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **254.94** | **260.75** | **506.94** | **512.75** | 1010.94 | 2× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、INT4）/ 4× 141GB（[H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8）/ 4× 192GB（[B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)、FP8） | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 計算機・デプロイリンク

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）が管理しています。*
