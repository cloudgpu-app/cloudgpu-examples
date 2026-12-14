# 24GB vs 32GB コンシューマー GPU（RTX 4090 / RTX 5090）オープンウェイト LLM 選定ガイド（2026）

[← データセット README に戻る（日本語）](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [単一 GPU 選定（日本語）](./GPU-TIER-SELECTION-GUIDE.ja.md) | [OOM 対策ガイド（日本語）](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**24 GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** と **32 GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** の単一 GPU で迷っている開発者向けに、**8K**・**32K** コンテキストで CPU オフロードなしに単一カードへ収まるオープンウェイト LLM を一覧化しました。

以下の数値はすべて、当社の **100 モデルオープンウェイトデータセット**（`open_llm_vram_dataset.csv`）および **単一 GPU 適合サマリー**（`open_llm_vram_gpu_fit_summary.csv`、同時実行数 = 1）から直接抽出した再現可能な計算値（`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）です。

---

## 1. 100 モデルカバレッジ比較：24GB vs 32GB 単一 GPU

| GPU ティア | INT4 (8K) | INT4 (32K) | FP8 / INT8 (8K) | FP8 / INT8 (32K) | FP16 / BF16 (8K) | FP16 / BF16 (32K) |
|---|---|---|---|---|---|---|
| **24 GB (RTX 4090)** | **76 / 100** | **61 / 100** | 54 / 100 | 49 / 100 | 38 / 100 | 35 / 100 |
| **32 GB (RTX 5090)** | **77 / 100** | **76 / 100** | 59 / 100 | 58 / 100 | 42 / 100 | 38 / 100 |

- **重要ポイント：** 24 GB から 32 GB へ上げると **32K INT4 で +15 モデル**（`61 → 76`）が追加で単一 GPU 稼働可能になり、**27B–32B クラス全体** を 8K 限定から 32K フル稼働へ引き上げられます。

---

## 2. 人気オープンウェイトモデルの適合比較：24GB vs 32GB（INT4 / Q4）

| モデル | 8K コンテキスト (GB) | 32K コンテキスト (GB) | 24GB (RTX 4090) 適合 | 32GB (RTX 5090) 適合 | モデル別 VRAM ページ |
|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 適合（8K・32K） | 適合（8K・32K） | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 適合（8K・32K） | 適合（8K・32K） | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 適合（8K・32K） | 適合（8K・32K） | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-14B** | **10.27** | **14.77** | 適合（8K・32K） | 適合（8K・32K） | [deepseek-r1-distill-qwen-14b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 8K のみ | **適合（8K・32K）** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-Coder-32B** | **20.22** | **26.22** | 8K のみ | **適合（8K・32K）** | [qwen2-5-coder-32b](https://cloudgpu.app/vram/qwen2-5-coder-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | 8K のみ | **適合（8K・32K）** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 8K のみ | **適合（8K・32K）** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. カスタムコンテキスト・同時実行の確認とデプロイ

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **コンシューマー・ワークステーション GPU ティア：** [RTX 4090 (24GB)](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）により維持・更新されています。*
