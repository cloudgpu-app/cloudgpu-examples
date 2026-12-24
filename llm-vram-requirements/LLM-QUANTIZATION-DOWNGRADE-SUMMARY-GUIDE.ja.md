# 量子化による単一 GPU ティア降格サマリー：24 GB / 48 GB / 80 GB に収まるモデル数は？（100 モデル、2026）

[← データセット README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [VRAM 内訳](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ja.md) | [単一 GPU ティア別カバレッジ](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。オープンウェイト LLM を **FP16 → FP8**、**FP8 → INT4**、または **FP16 → INT4** に量子化すると、実際にどれだけの GPU VRAM を削減でき、何モデルが新たに単一 **24 GB、48 GB、または 80 GB GPU** に収まるようになるのでしょうか？**100 モデル規模のオープンウェイトデータセット**（`open_llm_vram_dataset.csv`）から、**8K・32K・128K** コンテキスト（`concurrency=1`、FP16 KV Cache、`総 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）における 9 行の量子化降格サマリーテーブル（[`open_llm_vram_quantization_downgrade_summary.csv`](./open_llm_vram_quantization_downgrade_summary.csv) / [`.jsonl`](./open_llm_vram_quantization_downgrade_summary.jsonl)）を生成しました。

---

## 1. 量子化による VRAM 削減と単一 GPU ティア解放数（100 モデル、同時実行数 = 1）

| コンテキスト | 精度変換 | 削減 VRAM 中央値（GB） | 総 VRAM 削減率中央値（%） | 新たに 24 GB 適合（[4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | 新たに 48 GB 適合（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | 新たに 80 GB 適合（[A100](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)/[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)） |
|---|---|---:|---:|---:|---:|---:|
| **8K** | **FP16 → FP8** | 16.49 | 46.8% | +16 | +22 | +8 |
| **8K** | **FP8 → INT4** | 8.24 | 44.1% | +22 | +9 | +7 |
| **8K** | **FP16 → INT4** | **24.73** | **70.3%** | **+38** | **+31** | **+15** |
| **32K** | **FP16 → FP8** | 16.49 | 43.4% | +14 | +23 | +4 |
| **32K** | **FP8 → INT4** | 8.24 | 38.2% | +12 | +2 | +12 |
| **32K** | **FP16 → INT4** | **24.73** | **65.0%** | **+26** | **+25** | **+16** |
| **128K** | **FP16 → FP8** | 16.49 | 33.7% | +10 | +16 | +15 |
| **128K** | **FP8 → INT4** | 8.24 | 25.4% | +9 | +5 | +10 |
| **128K** | **FP16 → INT4** | **24.73** | **50.6%** | **+19** | **+21** | **+25** |

---

## 2. 量子化降格に関するよくある質問への直接回答

### FP16 → INT4 量子化で何モデルが単一 24 GB または 48 GB GPU に移行できますか？
**直接回答：** **8K コンテキスト**（`concurrency=1`）では、**FP16 から INT4** への量子化により中央値 **24.73 GB（`-70.3%`）** の VRAM を削減でき、単一 **24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 3090](https://cloudgpu.app/ja/rent-rtx-3090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に **+38 モデル**、単一 **48 GB GPU**（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [RTX 4090 48GB](https://cloudgpu.app/ja/rent-rtx-4090-48gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に **+31 モデル** が新たに収まります。**32K コンテキスト** でも、FP16 → INT4 により 24 GB で **+26 モデル**、48 GB で **+25 モデル** が新たに実行可能になります。

### FP16 → INT4 の総 VRAM 削減率が 8K の 70.3% から 128K の 50.6% に低下するのはなぜですか？
**直接回答：** 重みの量子化で削減される絶対 VRAM 中央値は、すべてのコンテキスト長で同じ **24.73 GB**（重みに比例する 5% のオーバーヘッドを含む）ですが、**FP16 KV Cache** は重みの量子化では縮小しません。128K 長コンテキストでは総 VRAM に占める KV Cache の割合が大きくなるため、総 VRAM 削減率は **70.3%**（8K）から **65.0%**（32K）、**50.6%**（128K）へと低下します。それでも単一 **80 GB GPU**（[A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）では新たに **+25 モデル** が動作可能になります。

---

## 3. 関連 CloudGPU リソース

- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **LLM 推論・vLLM 向け GPU レンタル：** [LLM 推論向け GPU](https://cloudgpu.app/ja/rent-gpu-for-llm-inference?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [vLLM ホスティング](https://cloudgpu.app/ja/rent-gpu-for-vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
