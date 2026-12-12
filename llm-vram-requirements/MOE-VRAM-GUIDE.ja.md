# MoE（混合専門家）モデル VRAM ガイドと「アクティブパラメータ」の誤解（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./MOE-VRAM-GUIDE.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。MoE（Mixture-of-Experts：混合専門家）型のオープンウェイト LLM をデプロイする際、最も多い誤解は**総パラメータ数（Total Parameters）**ではなく**アクティブパラメータ数（Active Parameters）**で VRAM を計算してしまうことです。

**結論：** **アクティブパラメータ数は推論の計算量と生成速度を決め、総パラメータ数が GPU VRAM の占有量を決めます。** ルーターが任意のトークンをどの専門家（Expert）にもルーティングする可能性があるため、フルスピードの GPU 推論では**すべての専門家ウェイトを VRAM に常駐させる必要**があります（CPU メモリへ手動オフロードすると速度が大きく低下します）。

以下の数値はすべて公開 **100 モデルデータセット**（`open_llm_vram_dataset.csv`、`32K` コンテキスト・`同時実行数 = 1`・FP16 KV Cache）から直接算出しており、公式 [CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と同一の計算式（`総 VRAM = 総パラメータ重み + KV Cache + 1 GB + 重みの 5%`）を使用しています。

---

## 1. 主要 MoE オープンウェイトモデル 12 選：32K コンテキスト VRAM マトリクス（同時実行数 = 1）

| MoE モデル | 総パラメータ数 | KV 方式 | FP16 / BF16 (GB) | FP8 / INT8 (GB) | INT4 / Q4 (GB) | INT4 @ 32K 推奨 GPU 構成 | モデル別 VRAM 詳細ページ |
|---|---:|---|---:|---:|---:|---|---|
| **Kimi K2 (1T MoE)** | 1000.0B | MLA | 2,103.14 | 1,053.14 | **528.14** | 4× B200 (768 GB) / 8× H100 (640 GB) | [/vram/kimi-k2](https://cloudgpu.app/vram/kimi-k2) |
| **DeepSeek-R1 (671B MoE)** | 671.0B | MLA | 1,412.24 | 707.69 | **355.42** | 2× B200 (384 GB) / 8× RTX 4090 48GB (384 GB) | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 4 Maverick (17B×128E)** | 400.0B | GQA | 847.00 | 427.00 | **217.00** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick) |
| **GLM-4.5 (355B MoE)** | 355.0B | GQA | 758.00 | 385.25 | **198.88** | 2× H200 (282 GB) / 4× H100 (320 GB) | [/vram/glm-4-5](https://cloudgpu.app/vram/glm-4-5) |
| **Qwen3-235B-A22B (MoE)** | 235.0B | GQA | 500.38 | 253.62 | **130.25** | 1× H200 (141 GB) / 2× H100 (160 GB) | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Mixtral 8x22B Instruct** | 141.0B | GQA | 304.10 | 156.05 | **82.03** | 1× H200 (141 GB) / 2× L40S (96 GB) | [/vram/mixtral-8x22b](https://cloudgpu.app/vram/mixtral-8x22b) |
| **GPT-OSS-120B (MoE)** | 116.8B | GQA | 248.53 | 125.89 | **64.57** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 4 Scout (17B×16E)** | 109.0B | GQA | 235.90 | 121.45 | **64.22** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/llama-4-scout](https://cloudgpu.app/vram/llama-4-scout) |
| **GLM-4.5-Air (106B MoE)** | 106.0B | GQA | 229.35 | 118.05 | **62.40** | 1× A100 80GB / 1× H100 (80 GB) | [/vram/glm-4-5-air](https://cloudgpu.app/vram/glm-4-5-air) |
| **Mixtral 8x7B Instruct** | 46.7B | GQA | 103.07 | 54.04 | **29.52** | 1× RTX 5090 (32 GB) / 1× L40S (48 GB) | [/vram/mixtral-8x7b](https://cloudgpu.app/vram/mixtral-8x7b) |
| **Qwen3-30B-A3B (MoE)** | 30.5B | GQA | 68.05 | 36.02 | **20.01** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/qwen3-30b-a3b](https://cloudgpu.app/vram/qwen3-30b-a3b) |
| **gpt-oss-20b (MoE)** | 21.0B | GQA | 46.60 | 24.55 | **13.53** | 1× RTX 4090 (24 GB) / 1× RTX 3090 (24 GB) | [/vram/gpt-oss-20b](https://cloudgpu.app/vram/gpt-oss-20b) |

---

## 2. MoE VRAM に関するよくある質問への直接回答

### Qwen3-30B-A3B はアクティブパラメータが 3B なのに、なぜ INT4 で 20.01 GB の VRAM が必要ですか？
**直接回答：** 総パラメータ **30.5B** すべてを VRAM にロードする必要があるためです：
- **INT4 @ 32K：** 重み `15.25 GB`（`30.5B × 4 ÷ 8`）+ KV Cache `3.00 GB` + オーバーヘッド `1.76 GB` = **20.01 GB**。単一 **24 GB GPU**（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）に収まります。
- **FP8 / INT8 @ 32K：** **36.02 GB**（単一 48 GB [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）；**FP16 @ 32K** は **68.05 GB**（単一 80 GB [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) / [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)）。

### Qwen3-235B-A22B は単一 GPU で動かせますか？
**直接回答：** はい。**INT4 @ 32K** での総 VRAM は **130.25 GB**（重み `117.50 GB` + KV Cache `5.88 GB` + オーバーヘッド `6.88 GB`）であり、単一 **141 GB H200** または **192 GB B200**、あるいは **2× H100（160 GB）** で稼働します。**FP8 @ 32K** では **253.62 GB**（2× H200 または 4× H100）が必要です。

### DeepSeek-R1（671B）の 32K コンテキスト KV Cache がわずか 2.14 GB なのはなぜですか？
**直接回答：** DeepSeek-R1 は **MLA（Multi-Head Latent Attention）** を採用し、KV Cache を低ランク潜在ベクトルへ圧縮しているため、32K 同時実行数 1 での KV Cache はわずか **2.14 GB** です（多くの 32B GQA モデルよりも小さい値です）。ただし VRAM の大半は重みが占めます：INT4 重み `335.50 GB`（合計 **355.42 GB**）、FP8 重み `671.00 GB`（合計 **707.69 GB**）、FP16 重み `1,342.00 GB`（合計 **1,412.24 GB**）。

---

## 3. CloudGPU での GPU 構成と料金体系

CloudGPU は **分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）** です。最新の料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイムの GPU 在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください。

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
