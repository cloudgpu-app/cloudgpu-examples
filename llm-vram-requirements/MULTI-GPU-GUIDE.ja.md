# マルチ GPU LLM VRAM 設計ガイド：2枚 / 4枚 / 8枚 テンソル並列（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./MULTI-GPU-GUIDE.md) | [简体中文](./MULTI-GPU-GUIDE.zh.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。本ガイドの数値はすべて公開データセット [`open_llm_vram_multi_gpu.csv`](./open_llm_vram_multi_gpu.csv)（`32K` コンテキスト、`同時実行数 = 1`、FP16 KV Cache）から直接算出しており、公式サイトの [CloudGPU GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と完全に同一の計算式を使用しています：

- **モデル重み（GB）** = `パラメータ数(B) × ビット数 ÷ 8`
- **KV Cache（GB）** = Hugging Face 公式 `config.json` に基づく GQA / MHA / MLA アーキテクチャ別計算式
- **ランタイムオーバーヘッド（GB）** = `1.0 GB + 重みの 5%`
- **最小 GPU 枚数** = `total_vram_gb` を収容できる最小の 2 のべき乗構成（`1`・`2`・`4`・`8` 枚。単一 8 GPU ノードに収まらない場合は `>8`）

---

## 主要オープンウェイト LLM マルチ GPU VRAM マトリクス（32K コンテキスト、同時実行数 = 1）

| モデル | 精度 | 合計 VRAM (GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | L40S (48 GB) | H100 (80 GB) | H200 (141 GB) | B200 (192 GB) | モデル別 VRAM 内訳 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1412.24** | >8 | >8 | >8 | >8 | >8 | **8×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | **8×** | **4×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **355.42** | >8 | >8 | **8×** | **8×** | **4×** | **2×** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **Llama 3.1 405B** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | **8×** | **8×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Llama 3.1 405B** | INT4 / Q4 | **229.38** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | **8×** | **4×** | **4×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **Qwen3-235B-A22B (MoE)** | INT4 / Q4 | **130.25** | **8×** | **8×** | **4×** | **2×** | **1×** | **1×** | [/vram/qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b) |
| **GPT-OSS-120B (MoE)** | FP16 / BF16 | **248.53** | >8 | **8×** | **8×** | **4×** | **2×** | **2×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | FP8 / INT8 | **125.89** | **8×** | **4×** | **4×** | **2×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **GPT-OSS-120B (MoE)** | INT4 / Q4 | **64.57** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/gpt-oss-120b](https://cloudgpu.app/vram/gpt-oss-120b) |
| **Llama 3.3 70B** | FP16 / BF16 | **159.26** | **8×** | **8×** | **4×** | **2×** | **2×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | FP8 / INT8 | **85.13** | **4×** | **4×** | **2×** | **2×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **48.06** | **4×** | **2×** | **2×** | **1×** | **1×** | **1×** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Qwen3-32B** | FP16 / BF16 | **77.88** | **4×** | **4×** | **2×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **43.44** | **2×** | **2×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **26.22** | **2×** | **1×** | **1×** | **1×** | **1×** | **1×** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |

---

## マルチ GPU に関するよくある質問への直接回答

### DeepSeek-R1（671B）を 32K コンテキストで動かすには何枚の GPU が必要ですか？
- **FP8（ネイティブ重み、合計約 707.69 GB）：** **8× H200（1,128 GB）** または **4× B200（768 GB）** が必要です。単一ノードの 8× H100（640 GB）では FP8 重み・KV Cache・オーバーヘッドをすべて収容できません。
- **INT4 / Q4（合計約 355.42 GB）：** **8× L40S（384 GB）**、**8× H100（640 GB）**、**4× H200（564 GB）**、または **2× B200（384 GB）** で動作します。
- **FP16 / BF16（合計約 1,412.24 GB）：** 単一ノードの **8× B200（1,536 GB）** が必要です。

### RTX 4090 × 2（48 GB）や RTX 5090 × 2（64 GB）で Llama 3.3 70B は動きますか？
- **32K コンテキスト**での **Llama 3.3 70B（INT4）** は **48.06 GB**（重み `35.30 GB` + KV Cache `10.00 GB` + オーバーヘッド `2.76 GB`）を必要とするため、RTX 4090 × 2（48 GB）をわずかに超過します。コンテキストを **8K** に抑えると **40.56 GB** となり、RTX 4090 × 2 に収まります。
- **RTX 5090 × 2（64 GB）** であれば、32K コンテキストでも約 15.94 GB の余裕を持って動作します。
- **FP8（85.13 GB）** や **FP16（159.26 GB）** の場合は、**2× H100（160 GB）**、**1× H200（141 GB、FP8）**、または **1× B200（192 GB、FP16）** をご検討ください。

### Qwen3-235B-A22B には H100 / H200 が何枚必要ですか？
- **INT4（130.25 GB）：** **1× H200（141 GB）**、**1× B200（192 GB）**、または **2× H100（160 GB）**。
- **FP8（253.62 GB）：** **4× H100（320 GB）**、**2× H200（282 GB）**、または **2× B200（384 GB）**。
- **FP16 / BF16（500.38 GB）：** **8× H100（640 GB）**、**4× H200（564 GB）**、または **4× B200（768 GB）**。

---

## CloudGPU の料金・在庫を確認する

CloudGPU は**分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）**です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください：

- [RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
