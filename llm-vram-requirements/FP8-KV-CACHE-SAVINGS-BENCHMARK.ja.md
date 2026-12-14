# FP8 vs FP16 KV Cache VRAM 削減ベンチマーク（100 オープンウェイト LLM、2026）

[← 日本語 README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [同時実行・バッチ VRAM](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ja.md) | [KV Cache / FP8 KV ガイド](./KV-CACHE-VRAM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。KV Cache を **FP16** から **FP8**（vLLM / SGLang の `--kv-cache-dtype fp8`）に量子化すると、モデル重みを変えずに KV Cache の VRAM 消費を **50%** 削減できます。当社の **100 モデルオープンウェイトデータセット**における **同時実行数 4（concurrency = 4）** の算出結果では、FP8 KV Cache を有効化することで単一 **80GB GPU（128K FP8）で最大 +21 モデル**、単一 **24GB GPU（32K INT4）で +20 モデル** が新たに収まります。

以下の集計値はすべて `open_llm_vram_concurrency_summary.csv`（36 行：6 種類の GPU 帯 × 3 精度 × 2 コンテキスト長、`open_llm_vram_concurrency_fp8kv.csv` から集計）に基づいています。

---

## 1. FP8 KV Cache 有効化により単一 GPU で追加稼働できるモデル数（`concurrency = 4`）

| 単一 GPU 帯 | 32K INT4（FP16 KV → FP8 KV） | 32K FP8（FP16 KV → FP8 KV） | 128K FP8（FP16 KV → FP8 KV） | GPU レンタル |
|---|---|---|---|---|
| **24 GB（RTX 4090）** | 36 → **56**（**+20**） | 27 → **39**（**+12**） | 6 → **16**（**+10**） | [rent-rtx-4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **32 GB（RTX 5090）** | 45 → **62**（**+17**） | 39 → **50**（**+11**） | 8 → **21**（**+13**） | [rent-rtx-5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **48 GB（L40S）** | 61 → **76**（**+15**） | 56 → **61**（**+5**） | 19 → **36**（**+17**） | [rent-l40s](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **80 GB（H100 / A100）** | 85 → **88**（**+3**） | 75 → **77**（**+2**） | 36 → **57**（**+21**） | [rent-h100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [rent-a100-80gb](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **141 GB（H200）** | 90 → **91**（**+1**） | 88 → **88**（+0） | 60 → **75**（**+15**） | [rent-h200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **192 GB（B200）** | 91 → **91**（+0） | 90 → **90**（+0） | 72 → **87**（**+15**） | [rent-b200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. FP8 KV Cache の効果が最も大きい 2 つのシナリオ

- **コンシューマー 24–32 GB GPU × 32K コンテキスト：** `concurrency=4, 32K INT4` では、FP8 KV により **24 GB で +20 モデル**、**32 GB で +17 モデル** が追加稼働でき、同じカードで単一実行から 4 同時実行へ移行できます。
- **データセンター 80–192 GB GPU × 128K 長コンテキスト：** `concurrency=4, 128K FP8` では KV Cache が VRAM の大半を占めるため、FP8 KV により **80 GB で +21 モデル**、**141 GB で +15 モデル**、**192 GB で +15 モデル** が新たに収まります。

---

## 3. ワークロードを検証してデプロイ

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）が管理しています。*
