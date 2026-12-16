# 2×・4× データセンター GPU LLM ガイド：A100 / H100 / H200 / B200（160GB–768GB）サイジング（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [8× H100 vs H200 vs B200 クラスターガイド](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md) | [マルチ GPU 適合マトリクス CSV](./open_llm_vram_multi_gpu_fit_matrix.csv)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。多くの本番 LLM デプロイではフル 8 GPU ノードは不要です。**2×・4× データセンター GPU 構成**（合計 **160 GB〜768 GB VRAM**）だけで、INT4/FP8 におけるオープンウェイト LLM の **91%〜100%** をカバーでき、**4× B200（768 GB）** では **DeepSeek-R1/V3 671B（FP8・128K コンテキスト、714.13 GB）** も実行可能です。

以下の数値はすべて当社の **100 モデル・オープンウェイトデータセット**（`open_llm_vram_dataset.csv` および `open_llm_vram_multi_gpu_fit_matrix.csv`、単一同時実行、`合計 VRAM = 重み + KV キャッシュ + 1.0 GB + 重み × 5%`）から直接算出しています。

---

## 1. 100 個のオープンウェイト LLM のうち 2×・4× データセンター GPU 構成に収まるモデル数

| 構成（合計 VRAM） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 主な容量マイルストーン |
|---|---|---|---|---|
| **2× A100 / 2× H100 80GB（160 GB）** | **91 / 91 / 91** | **90 / 90 / 88** | **84 / 82 / 77** | **70B FP16 32K**（`159.26 GB`）と **123B–141B FP8 32K** に対応 |
| **2× H200 141GB（282 GB）** | **95 / 95 / 94** | **91 / 91 / 91** | **89 / 89 / 88** | **Qwen3-235B-A22B FP8 128K**（`271.25 GB`）と **405B INT4 128K** に対応 |
| **4× A100 / 4× H100 80GB（320 GB）** | **95 / 95 / 95** | **91 / 91 / 91** | **90 / 90 / 89** | **480B INT4 128K**（`284.00 GB`）と **141B FP16 32K**（`304.10 GB`）に対応 |
| **2× B200 192GB（384 GB）** | **99 / 99 / 99** | **92 / 91 / 91** | **90 / 90 / 90** | わずか 2 GPU で **DeepSeek-R1/V3 671B INT4 128K**（`361.85 GB`）に対応 |
| **4× H200 141GB（564 GB）** | **100 / 100 / 100** | **95 / 95 / 95** | **91 / 91 / 91** | **100/100 INT4 128K**（1T Kimi K2 含む）＋ **480B FP8 128K** に対応 |
| **4× B200 192GB（768 GB）** | **100 / 100 / 100** | **99 / 99 / 99** | **92 / 92 / 91** | わずか 4 GPU で **DeepSeek-R1/V3 671B FP8 128K**（`714.13 GB`）に対応 |

---

## 2. クイック選定基準（TP=2 / TP=4 データセンターノード）

- **2× A100 / 2× H100（160 GB）**：**70B FP16**（32K まで）と **123B–141B FP8**（32K まで）に最適。
- **2× H200（282 GB）または 4× A100 / 4× H100（320 GB）**：**Qwen3-235B-A22B FP8 128K**（`271.25 GB`）および **Llama 3.1 405B / Qwen3-Coder-480B INT4 128K** に対応。
- **2× B200（384 GB）**：わずか **2 GPU** で **DeepSeek-R1/V3 671B INT4 128K**（`361.85 GB`、INT4 で **99/100** モデル）を実行可能。
- **4× H200（564 GB）**：**INT4 128K で 100/100 モデル**（**Kimi K2 1T MoE** `534.58 GB` 含む）および **FP8 128K で 95/100**（480B まで）を達成。
- **4× B200（768 GB）**：**FP8 128K で 99/100 モデル** を達成し、8 GPU ノードの半分で **DeepSeek-R1/V3 671B FP8 128K**（`714.13 GB`）を実行可能。

---

## 3. GPU レンタル・計算機リンク

- **A100 80GB をレンタル：** [https://cloudgpu.app/ja/rent-a100-80gb](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H100 80GB をレンタル：** [https://cloudgpu.app/ja/rent-h100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H200 141GB をレンタル：** [https://cloudgpu.app/ja/rent-h200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **B200 192GB をレンタル：** [https://cloudgpu.app/ja/rent-b200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄で即座に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
