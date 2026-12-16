# 8× H100 vs 8× H200 vs 8× B200 クラスター LLM VRAM・デプロイガイド：235B–1T オープンウェイトモデル（2026）

[← データセット README に戻る](./README.ja.md) | [オンライン VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [マルチ GPU ガイド（2×/4×/8×）](./MULTI-GPU-GUIDE.ja.md) | [H100 vs H200 vs B200 ガイド](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。235B〜1T パラメータ級の最先端オープンウェイト LLM を単一 8-GPU ノードで動かす場合、鍵となるのはノード全体の HBM 総容量です：**8× H100（640 GB）**、**8× H200（1,128 GB）**、**8× B200（1,536 GB）**。

以下の数値はすべて当社の **100 モデル・オープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = 重み + KV キャッシュ + 1.0 GB + 重み × 5%`）から直接算出しています。

---

## 1. 100 個のオープンウェイト LLM のうち各 8× GPU クラスターに収まるモデル数

| クラスター構成（合計 VRAM） | INT4 / AWQ / GPTQ（8K / 32K / 128K） | FP8 / INT8（8K / 32K / 128K） | FP16 / BF16（8K / 32K / 128K） | 主な容量マイルストーン |
|---|---|---|---|---|
| **8× H100（640 GB）** | **100 / 100** | **95 / 100** | **91 / 100** | 全 100 モデルを INT4 128K で実行可能；FP8 は 480B、FP16 は 235B まで対応 |
| **8× H200（1,128 GB）** | **100 / 100** | **100 / 100** | **95 / 100** | **FP8 128K で 100/100 達成**（671B・1T MoE 含む）＋ 355B–480B を FP16 で実行可能 |
| **8× B200（1,536 GB）** | **100 / 100** | **100 / 100** | **99 / 100** | 単一ノードで **DeepSeek-R1/V3 671B のフル FP16/BF16（128K）** に対応 |

---

## 2. 最先端 235B–1T モデルの VRAM・8 GPU ノード選定マトリクス

| モデル | INT4 128K (GB) | FP8 32K (GB) | FP8 128K (GB) | FP16 32K (GB) | FP16 128K (GB) | 最小 8× ノード（FP8 / FP16） | モデル専用 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Qwen3-235B-A22B (MoE)** | **147.88** | **253.62** | **271.25** | **500.38** | **518.00** | 8× H100 / 8× H100 | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **GLM-4.5 (355B MoE)** | **233.38** | **385.25** | **419.75** | **758.00** | **792.50** | 8× H100 / 8× H200 | [glm-4-5](https://cloudgpu.app/vram/glm-4-5?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 4 Maverick (17B×128E)** | **235.00** | **427.00** | **445.00** | **847.00** | **865.00** | 8× H100 / 8× H200 | [llama-4-maverick](https://cloudgpu.app/vram/llama-4-maverick?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | **276.62** | **442.00** | **489.25** | **867.25** | **914.50** | 8× H100 / 8× H200 | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-Coder-480B-A35B (MoE)** | **284.00** | **512.75** | **536.00** | **1,016.75** | **1,040.00** | 8× H100 / 8× H200 | [qwen3-coder-480b-a35b](https://cloudgpu.app/vram/qwen3-coder-480b-a35b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-V3 (671B MoE)** | **361.85** | **707.69** | **714.13** | **1,412.24** | **1,418.68** | 8× H200 / 8× B200 | [deepseek-v3](https://cloudgpu.app/vram/deepseek-v3?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Kimi K2 (1T MoE)** | **534.58** | **1,053.14** | **1,059.58** | 2,103.14 | 2,109.58 | 8× H200 / マルチノード | [kimi-k2](https://cloudgpu.app/vram/kimi-k2?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 3. 単一ノード（TP=8）のクイック選定基準

- **8× H100（640 GB）を選ぶ場合**：1T までの全モデルを **INT4/AWQ** で動かす場合、480B までを **FP8**（Llama 3.1 405B、Llama 4 Maverick、Qwen3-Coder-480B-A35B）で動かす場合、または 235B（Qwen3-235B-A22B）を **FP16** で動かす場合。
- **8× H200（1,128 GB）を選ぶ場合**：**DeepSeek-R1/V3（671B）** や **Kimi K2（1T）** を **ネイティブ FP8・128K コンテキスト** で単一ノード実行したい場合、または Llama 3.1 405B・Llama 4 Maverick・Qwen3-Coder-480B-A35B を **フル FP16/BF16** で動かしたい場合。
- **8× B200（1,536 GB）を選ぶ場合**：**DeepSeek-R1/V3（671B）をフル FP16/BF16・128K コンテキスト**（1,418.68 GB）で単一ノード実行したい場合、または **FP8 671B–1T** の高同時実行向けに **470 GB 超の KV キャッシュ余剰** を確保したい場合。

---

## 4. GPU レンタル・計算機リンク

- **H100 80GB をレンタル：** [https://cloudgpu.app/ja/rent-h100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **H200 141GB をレンタル：** [https://cloudgpu.app/ja/rent-h200](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **B200 192GB をレンタル：** [https://cloudgpu.app/ja/rent-b200](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄で即座に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
