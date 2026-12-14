# L40S (48GB) オープンウェイト LLM VRAM 選定ガイド（2026）

[← データセット README に戻る（日本語）](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [24GB vs 32GB 単一GPU（日本語）](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ja.md) | [H100 vs H200 vs B200（日本語）](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。単一 **48 GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** は 24–32 GB のコンシューマー GPU と 80 GB のデータセンター GPU の中間に位置し、1 枚で **8K INT4 の 85/100 モデル**、**32K FP8 の 75/100 モデル** を収容できます。

以下の数値はすべて、当社の **100 モデルオープンウェイトデータセット**（`open_llm_vram_dataset.csv`）および **単一 GPU 適合サマリー**（`open_llm_vram_gpu_fit_summary.csv`、同時実行数 = 1）から直接抽出した再現可能な計算値（`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）です。

---

## 1. 48GB (L40S) 単一 GPU 100 モデルカバレッジ

| 精度 | 8K コンテキスト | 32K コンテキスト | 128K コンテキスト |
|---|---|---|---|
| **INT4 / AWQ / Q4 (4-bit)** | **85 / 100** | **77 / 100** | **61 / 100** |
| **FP8 / INT8 (8-bit)** | **76 / 100** | **75 / 100** | 56 / 100 |
| **FP16 / BF16 (16-bit)** | 54 / 100 | 52 / 100 | 40 / 100 |

---

## 2. 1× 48GB (L40S) で活躍する 27B–72B 代表モデル

| モデル | 精度 | 8K コンテキスト (GB) | 32K コンテキスト (GB) | 1× L40S (48GB) 適合 | モデル別 VRAM ページ |
|---|---|---|---|---|---|
| **Gemma 3 27B** | FP8 / INT8 | **33.64** | **45.27** | **適合（8K・32K）** | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **適合（8K・32K）** | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | FP8 / INT8 | **37.44** | **43.44** | **適合（8K・32K）** | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | 48.06（FP8 KV 推奨） | **適合（8K；32K は FP8 KV 併用）** | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B** | INT4 / Q4 | **41.67** | 49.17（FP8 KV 推奨） | **適合（8K；32K は FP8 KV 併用）** | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

- **48GB で 70B INT4 32K を動かすコツ：** vLLM で `--kv-cache-dtype fp8` を有効にすると 32K KV Cache の VRAM が半減し、**Llama 3.3 70B INT4** と **Qwen2.5-72B INT4** の両方が 48 GB 以内に収まります。

---

## 3. L40S のデプロイとカスタムワークロード確認

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **L40S (48GB) をレンタル：** [https://cloudgpu.app/ja/rent-l40s](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）により維持・更新されています。*
