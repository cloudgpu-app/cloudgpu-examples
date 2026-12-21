# マルチ GPU クラスター VRAM カバレッジサマリーガイド（2× / 4× / 8×、100 モデル対象、2026）

[← 日本語データセット総覧へ戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [マルチ GPU ガイド（日本語）](./MULTI-GPU-GUIDE.ja.md) | [8× H100 vs H200 vs B200 クラスター（日本語）](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。単一 GPU から **2×・4×・8× GPU** へ拡張すると、何個多くのオープンウェイト LLM が動作可能になるでしょうか？当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_dataset.csv`）から 54 行の派生マルチ GPU サマリー表（[`open_llm_vram_multi_gpu_summary.csv`](./open_llm_vram_multi_gpu_summary.csv) / [`.jsonl`](./open_llm_vram_multi_gpu_summary.jsonl)）を作成し、**32K コンテキスト**における適合モデル数・単一 GPU 比の追加対応数・VRAM 余裕量の中央値を算出しました（計算式：`総 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`、同時実行数 1、FP16 KV Cache）。

---

## 1. INT4 / Q4 マルチ GPU カバレッジ一覧（32K コンテキスト、100 モデル）

| GPU モデル | 構成 | 合計 VRAM (GB) | 1× 適合数 | クラスター適合数 | 1× 比の増加 | 余裕量中央値 (GB) |
|---|---|---:|---:|---:|---:|---:|
| **RTX 4090 (24 GB)** | **2×** | 48 | 61 | **77** | +16 | 35.60 |
| **RTX 4090 (24 GB)** | **4×** | 96 | 61 | **90** | +29 | 81.24 |
| **RTX 4090 (24 GB)** | **8×** | 192 | 61 | **91** | +30 | 177.23 |
| **RTX 5090 (32 GB)** | **2×** | 64 | 76 | **86** | +10 | 49.35 |
| **RTX 5090 (32 GB)** | **4×** | 128 | 76 | **90** | +14 | 113.24 |
| **RTX 5090 (32 GB)** | **8×** | 256 | 76 | **94** | +18 | 241.04 |
| **L40S / RTX 4090 48GB** | **2×** | 96 | 77 | **90** | +13 | 81.24 |
| **L40S / RTX 4090 48GB** | **4×** | 192 | 77 | **91** | +14 | 177.23 |
| **L40S / RTX 4090 48GB** | **8×** | 384 | 77 | **99** | +22 | 367.67 |
| **A100 / H100 (80 GB)** | **2×** | 160 | 89 | **91** | +2 | 145.23 |
| **A100 / H100 (80 GB)** | **4×** | 320 | 89 | **95** | +6 | 305.03 |
| **A100 / H100 (80 GB)** | **8×** | 640 | 89 | **100** | +11 | 623.11 |
| **H200 (141 GB)** | **2×** | 282 | 91 | **95** | +4 | 267.03 |
| **H200 (141 GB)** | **4×** | 564 | 91 | **100** | +9 | 547.11 |
| **H200 (141 GB)** | **8×** | 1,128 | 91 | **100** | +9 | 1,111.11 |
| **B200 (192 GB)** | **2×** | 384 | 91 | **99** | +8 | 367.67 |
| **B200 (192 GB)** | **4×** | 768 | 91 | **100** | +9 | 751.11 |
| **B200 (192 GB)** | **8×** | 1,536 | 91 | **100** | +9 | 1,519.11 |

---

## 2. 8× データセンタークラスター精度別比較（32K コンテキスト）

| 8× クラスター | 合計 VRAM (GB) | FP16 / BF16 適合 | FP8 / INT8 適合 | INT4 / Q4 適合 |
|---|---:|---:|---:|---:|
| **8× A100 / H100 (80 GB)** | 640 | 91 / 100 | 95 / 100 | **100 / 100** |
| **8× H200 (141 GB)** | 1,128 | 95 / 100 | **100 / 100** | **100 / 100** |
| **8× B200 (192 GB)** | 1,536 | **99 / 100** | **100 / 100** | **100 / 100** |

---

## 3. マルチ GPU 構成のよくある質問への直接回答

### 32K コンテキストで全 100 モデルを動かせる最小のマルチ GPU 構成は？
**直接回答：** **INT4 / Q4** では **4× H200 (564 GB)**、**8× A100 / H100 (640 GB)**、または **4× B200 (768 GB)** で **全 100 / 100 モデル**（1T パラメータの Kimi K2 を含む）に対応します。**FP8 / INT8** では **8× H200 (1,128 GB)** または **8× B200 (1,536 GB)** が **全 100 / 100 モデル**をカバーします。80GB 以上のデータセンター GPU を使わない構成でも、**8× L40S / RTX 4090 48GB (384 GB)** なら INT4 で **99 / 100 モデル**に対応します。

### 1× から 4× RTX 4090 / RTX 5090 に増やすと何モデル増えますか？
**直接回答：** 32K・INT4 において、1× から **4× RTX 4090 (96 GB)** にすると **+29 モデル**増加し（**61 → 90 モデル**）、70B クラスまで十分な KV 余裕を持って動作します。**4× RTX 5090 (128 GB)** も **90 / 100 モデル**、**8× RTX 5090 (256 GB)** は **94 / 100 モデル**をカバーします。

---

## 4. 関連 CloudGPU リソース

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU レンタルページ：** [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止。最新料金は公式サイトをご確認ください）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫（デプロイ画面をご確認ください）：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ガイドは **CloudGPU チーム**（`https://cloudgpu.app`）がメンテナンスしています。*
