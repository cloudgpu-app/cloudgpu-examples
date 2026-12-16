# マルチ GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM ガイド：48GB–384GB 構成サイジング（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [24GB vs 32GB 単一 GPU ガイド](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ja.md) | [8× H100 vs H200 vs B200 クラスターガイド](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**RTX 4090 24GB**・**RTX 5090 32GB**・**RTX 4090 48GB** で構成したマルチ GPU ノードは合計 **48 GB〜384 GB の VRAM** をカバーし、**70B INT4/FP8** から **8× RTX 4090 48GB での DeepSeek-R1/V3 671B（INT4 128K、361.85 GB）** まで幅広く対応します。

以下の数値はすべて当社の **100 モデル・オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV キャッシュ + 1.0 GB + 重み × 5%`）から直接算出しています。

---

## 1. 100 個のオープンウェイト LLM のうち各マルチ GPU 4090/5090 構成に収まるモデル数

| マルチ GPU 構成（合計 VRAM） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 主な容量マイルストーン |
|---|---|---|---|---|
| **2× RTX 4090 24GB（48 GB）** | **85 / 77 / 61** | **76 / 75 / 56** | **54 / 52 / 40** | 70B INT4 8K（`40.56 GB`）および 32B FP8 32K（`37.44 GB`）の入門構成 |
| **2× RTX 5090 32GB（64 GB）** | **88 / 86 / 74** | **77 / 77 / 62** | **61 / 59 / 50** | 70B–72B INT4 32K（`48.06 GB`）を余裕をもって実行可能 |
| **4× RTX 4090 24GB / 2× RTX 4090 48GB（96 GB）** | **90 / 90 / 87** | **85 / 85 / 76** | **76 / 76 / 62** | **70B–72B FP8 32K**（`85.13–87.34 GB`）と **32B FP16 32K** に対応 |
| **4× RTX 5090 32GB（128 GB）** | **91 / 90 / 90** | **88 / 88 / 85** | **77 / 77 / 76** | **70B–72B FP8 128K**（`115.13–117.34 GB`）と **123B INT4 128K** に対応 |
| **8× RTX 4090 24GB / 4× RTX 4090 48GB（192 GB）** | **92 / 91 / 91** | **90 / 90 / 90** | **85 / 85 / 82** | **70B–72B FP16 32K**、**123B–141B FP8 128K**、**235B INT4 128K** に対応 |
| **8× RTX 5090 32GB（256 GB）** | **95 / 94 / 93** | **91 / 91 / 90** | **88 / 88 / 88** | **235B FP8 32K**（`253.62 GB`）と **355B–400B INT4 128K** に対応 |
| **8× RTX 4090 48GB（384 GB）** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | **DeepSeek-R1/V3 671B INT4 128K**（`361.85 GB`）を実行可能 |

---

## 2. クイック選定基準（コンシューマー / ワークステーション多卡）

- **2× RTX 4090 24GB（48 GB）または 2× RTX 5090 32GB（64 GB）**：**70B–72B INT4**（8K–32K）および **32B FP8/INT8** 推論に最適。
- **4× RTX 4090 24GB / 2× RTX 4090 48GB（96 GB）または 4× RTX 5090 32GB（128 GB）**：**70B–72B FP8 128K 長コンテキスト** や **Llama 4 Scout / Mistral Large 123B INT4** に対応。
- **8× RTX 4090 24GB / 4× RTX 4090 48GB（192 GB）**：単一 B200 と同等の **192 GB** 容量で、**70B FP16**・**123B–141B FP8 128K**・**Qwen3-235B-A22B INT4 128K**（`147.88 GB`）に対応。
- **8× RTX 5090 32GB（256 GB）および 8× RTX 4090 48GB（384 GB）**：**355B–480B INT4**（`233–284 GB`）および **DeepSeek-R1/V3 671B INT4 128K**（`361.85 GB`、INT4 で **99/100** モデル対応）を解放。

---

## 3. GPU レンタル・計算機リンク

- **RTX 4090 24GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **RTX 4090 48GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-4090-48gb](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **RTX 5090 32GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄で即座に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
