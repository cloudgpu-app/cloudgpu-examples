# パラメータ規模別オープンウェイト LLM VRAM リファレンス（≤4B〜1T MoE、2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [パラメータ規模別サマリー CSV](./open_llm_vram_param_tier_summary.csv) | [単一 GPU 選定ガイド](./GPU-TIER-SELECTION-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**7B**・**32B**・**70B**・**120B**・**671B** のオープンウェイト LLM を動かすには実際に何 GB の VRAM が必要でしょうか？下表では、当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_param_tier_summary.csv`、同時実行数 = 1、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）を **6 つのパラメータ規模帯** に分類し、中央値・最小〜最大範囲および代表的な GPU 構成をまとめています。

---

## 1. パラメータ規模別 VRAM 中央値と範囲（8K コンテキスト・同時実行数 1）

| パラメータ規模 | データセット内モデル数 | INT4 / Q4 (GB) | FP8 / INT8 (GB) | FP16 / BF16 (GB) | 代表的な GPU クラス（INT4 → FP8） |
|---|---:|---:|---:|---:|---|
| **≤ 4B（エッジ / 小型）** | 17 | **2.95** (1.35–6.00) | **4.29** (1.61–7.99) | **6.94** (2.12–11.98) | `1× RTX 3090 (24GB)` |
| **7B–14B（標準小型）** | 32 | **6.40** (5.43–14.44) | **10.93** (9.42–21.63) | **19.85** (17.23–36.02) | `1× RTX 3090 / 4090 (24GB)` |
| **15B–35B（中規模）** | 26 | **18.22** (9.48–21.14) | **33.77** (17.72–39.41) | **65.80** (34.21–75.95) | `1× RTX 4090 (24GB)` → `1× L40S 48GB` |
| **40B–80B（大型 Dense）** | 10 | **40.56** (24.00–44.45) | **77.63** (45.99–85.40) | **151.76** (89.99–167.30) | `1× L40S 48GB` → `1× A100/H100 80GB` |
| **90B–250B（超大型 / MoE）** | 6 | **65.61** (58.09–125.84) | **128.55** (113.74–249.22) | **254.44** (225.04–495.97) | `1× A100/H100 80GB` → `1× H200 141GB` |
| **300B–1T（最先端 MoE）** | 9 | **353.81** (190.25–526.54) | **706.09** (376.62–1,051.54) | **1,410.64** (749.38–2,101.54) | `8× RTX 4090 48GB` → `8× H200 141GB` |

---

## 2. 32K コンテキストにおける VRAM 中央値と範囲（同時実行数 1）

| パラメータ規模 | INT4 / Q4 32K (GB) | FP8 / INT8 32K (GB) | FP16 / BF16 32K (GB) | 32K での GPU 選定ポイント |
|---|---:|---:|---:|---|
| **≤ 4B** | **4.83** (1.63–15.00) | **6.29** (1.89–16.99) | **8.81** (2.40–20.98) | FP16 でも単一 24GB GPU に余裕で収まる |
| **7B–14B** | **9.51** (6.20–33.19) | **13.77** (10.40–40.39) | **22.60** (18.71–54.77) | INT4/FP8 は単一 24GB、FP16 は 32GB/48GB 推奨 |
| **15B–35B** | **22.35** (10.19–30.88) | **38.78** (18.43–45.27) | **69.87** (34.92–81.58) | INT4 は RTX 5090 (32GB)、FP8 は単一 48GB に対応 |
| **40B–80B** | **48.06** (27.00–51.95) | **85.13** (48.99–92.90) | **159.26** (92.99–174.80) | 70B INT4 は 32K で 48GB 超過 → 単一 80GB を推奨 |
| **90B–250B** | **70.57** (62.40–130.25) | **133.52** (118.05–253.62) | **259.42** (229.35–500.38) | INT4 は単一 80GB、FP8 は単一 H200 141GB |
| **300B–1T** | **355.42** (198.88–528.14) | **707.69** (385.25–1,053.14) | **1,412.24** (758.00–2,103.14) | MLA により 671B–1T でも 32K KV 増加は 2 GB 未満 |

---

## 3. デプロイおよび計算機リンク

- **単一 / マルチ GPU をレンタル：** [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S 48GB](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 80GB](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 141GB](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 192GB](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金（分単位課金・1 分から利用可能・破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ドキュメントは **CloudGPU チーム**（`https://cloudgpu.app`）によりメンテナンスされています。*
