# 単一 48GB GPU LLM ガイド：RTX 4090 48GB vs L40S 48GB（32B FP8・70B INT4 VRAM 要件、2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [単一 3090 vs 4090 vs 5090 ガイド](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ja.md) | [単一 80GB A100 vs H100 ガイド](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。単一の **48 GB GPU**（**RTX 4090 48GB** または **L40S 48GB**）は、**27B〜32B モデルを FP8・32K コンテキストで動かす場合**（`36.02〜45.27 GB`）や、**70B〜72B モデルを INT4・8K コンテキストで動かす場合**（`40.56〜41.67 GB`）の入門単一カード構成となります。

以下の数値はすべて、当社の **100 モデル・オープンウェイト LLM データセット**（`open_llm_vram_dataset.csv`、同時実行数 = 1、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）から直接算出しています。

---

## 1. 100 種類のオープンウェイト LLM のうち、1× 48GB GPU に収まるモデル数

| 量子化精度 | 8K コンテキスト（≤ 48 GB） | 32K コンテキスト（≤ 48 GB） | 128K コンテキスト（≤ 48 GB） | 1× 32GB RTX 5090 比の増加数（8K / 32K） |
|---|---|---|---|---|
| **INT4 / AWQ / GPTQ（4-bit）** | **85 / 100** | **77 / 100** | **61 / 100** | +8 モデル / +1 モデル |
| **FP8 / INT8（8-bit）** | **76 / 100** | **75 / 100** | **56 / 100** | **+17 モデル / +17 モデル** |
| **FP16 / BF16（16-bit）** | **54 / 100** | **52 / 100** | **40 / 100** | +12 モデル / +14 モデル |

---

## 2. 1× 48GB GPU で利用可能になる代表的な 27B〜72B モデル

| モデル | INT4 8K (GB) | INT4 32K (GB) | FP8 8K (GB) | FP8 32K (GB) | 単一 48GB GPU 適合サマリー | 専用 VRAM ページ |
|---|---|---|---|---|---|---|
| **Gemma 3 27B IT** | **19.26** | **30.88** | **33.64** | **45.27** | 1× 48GB で **FP8・最大 32K** に対応 | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-30B-A3B (MoE)** | **17.76** | **20.01** | **33.77** | **36.02** | 1× 48GB で **FP8・最大 32K** に対応（約 12 GB の余裕あり） | [qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | **37.44** | **43.44** | 1× 48GB で **FP8・最大 32K** に対応 | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1-Distill-Qwen-32B** | **20.22** | **26.22** | **37.44** | **43.44** | 1× 48GB で **FP8・最大 32K** に対応 | [deepseek-r1-distill-qwen-32b](https://cloudgpu.app/vram/deepseek-r1-distill-qwen-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | **40.56** | 48.06 | 77.63 | 85.13 | 1× 48GB で **INT4・8K** に対応（32K は 80GB または FP8 KV が必要） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen2.5-72B-Instruct** | **41.67** | 49.17 | 79.84 | 87.34 | 1× 48GB で **INT4・8K** に対応（32K は 80GB または FP8 KV が必要） | [qwen2-5-72b](https://cloudgpu.app/vram/qwen2-5-72b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. デプロイおよび計算機リンク

- **RTX 4090 48GB をレンタル：** [https://cloudgpu.app/ja/rent-rtx-4090-48gb](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **L40S 48GB をレンタル：** [https://cloudgpu.app/ja/rent-l40s](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金（分単位課金・1 分から利用可能・破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*本ドキュメントは **CloudGPU チーム**（`https://cloudgpu.app`）によりメンテナンスされています。*
