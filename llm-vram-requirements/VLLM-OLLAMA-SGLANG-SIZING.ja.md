# vLLM・Ollama・SGLang VRAM サイジングと OOM トラブルシューティングガイド（2026）

[← 日本語データセットカードへ戻る](./README.ja.md) | [English Version](./VLLM-OLLAMA-SGLANG-SIZING.md) | [オンライン VRAM 計算機（日本語）](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)

私たちは **CloudGPU チーム**（[cloudgpu.app](https://cloudgpu.app/ja/rent-gpu?utm_source=dataset&utm_medium=github&utm_campaign=v4)）です。以下の基準 VRAM 数値はすべて公開データセット `open_llm_vram_dataset.csv` および `open_llm_vram_concurrency_fp8kv.csv` から直接取得しており、公式 [CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) と同一の計算式を使用しています：

- **モデル重み（GB）** = `パラメータ数 × ビット幅 ÷ 8`
- **KV Cache（GB）** = 公式 `config.json` に基づく GQA / MHA / MLA 計算式
- **ランタイムオーバーヘッド（GB）** = `1.0 GB + 重みの 5%`

---

## 1. vLLM・SGLang・Ollama の VRAM 確保方式の違い

同じモデル重みとコンテキスト長であっても、推論エンジンごとに起動時の VRAM 確保挙動が異なります：

| 推論エンジン | デフォルトの VRAM 挙動 | 主なメモリ制御フラグ | 一般的な余裕確保のコツ |
|---|---|---|---|
| **vLLM** | 起動時に総 VRAM の一定割合を PagedAttention KV Cache プールとして事前確保（デフォルト `0.90`）。 | `--gpu-memory-utilization`、`--max-model-len`、`--max-num-seqs`、`--kv-cache-dtype fp8`、`--enforce-eager` | CUDA graph OOM や GPU 共有時は `0.85` へ下げ、実ワークロードに合わせて `--max-model-len` を制限する。 |
| **SGLang** | 空き VRAM の一定割合を RadixAttention KV Cache 用に静的確保（デフォルト約 `0.88–0.90`）。 | `--mem-fraction-static`、`--context-length`、`--kv-cache-dtype fp8_e5m2`、`--disable-cuda-graph` | 長コンテキストや高並列時は `--mem-fraction-static` を `0.80–0.85` に下げる。 |
| **Ollama (llama.cpp)** | `num_ctx`（未指定時は `2048`/`4096` が多い）と `OLLAMA_NUM_PARALLEL` に応じて動的確保。 | `OLLAMA_MAX_LOADED_MODELS`、`OLLAMA_NUM_PARALLEL`、`OLLAMA_FLASH_ATTENTION=1`、`OLLAMA_KV_CACHE_TYPE=q8_0` | 24 GB / 48 GB GPU で `num_ctx` を `32K`/`128K` に上げると、警告なしで CPU へオフロードされ急激に遅くなる点に注意。 |

---

## 2. モデル・コンテキスト・同時実行数別の基準 VRAM 予算

### 単一同時実行ベースライン（`concurrency = 1`、FP16 KV Cache）

| モデル | 精度 | 8K 総 VRAM (GB) | 32K 総 VRAM (GB) | 128K 総 VRAM (GB) | モデル別 VRAM 詳細ページ |
|---|---|---:|---:|---:|---|
| **Llama 3.1 8B** | FP16 / BF16 | **18.86** | **21.86** | **33.86** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Llama 3.1 8B** | INT4 / Q4 | **6.22** | **9.22** | **21.22** | [/vram/llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b) |
| **Qwen3-14B** | FP8 / INT8 | **17.79** | **21.54** | **36.54** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-14B** | INT4 / Q4 | **10.02** | **13.77** | **28.77** | [/vram/qwen3-14b](https://cloudgpu.app/vram/qwen3-14b) |
| **Qwen3-32B** | FP16 / BF16 | **71.88** | **77.88** | **101.88** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | FP8 / INT8 | **37.44** | **43.44** | **67.44** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Qwen3-32B** | INT4 / Q4 | **20.22** | **26.22** | **50.22** | [/vram/qwen3-32b](https://cloudgpu.app/vram/qwen3-32b) |
| **Llama 3.3 70B** | FP8 / INT8 | **77.63** | **85.13** | **115.13** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **Llama 3.3 70B** | INT4 / Q4 | **40.56** | **48.06** | **78.06** | [/vram/llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **706.09** | **707.69** | **714.13** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |
| **DeepSeek-R1 (671B MoE)** | INT4 / Q4 | **353.81** | **355.42** | **361.85** | [/vram/deepseek-r1](https://cloudgpu.app/vram/deepseek-r1) |

### 4 並列比較（`concurrency = 4`）：FP16 KV Cache vs FP8 KV Cache

| モデル（INT4 / Q4 重み） | コンテキスト | 並列数 | FP16 KV (GB) | FP16 KV 総計 (GB) | FP8 KV (GB) | FP8 KV 総計 (GB) | 削減量 (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** | 32K | 4 | 32.00 | **50.22** | 16.00 | **34.22** | **16.00** |
| **Qwen3-32B** | 128K | 4 | 128.00 | **146.22** | 64.00 | **82.22** | **64.00** |
| **Llama 3.3 70B** | 32K | 4 | 40.00 | **78.06** | 20.00 | **58.06** | **20.00** |
| **Llama 3.3 70B** | 128K | 4 | 160.00 | **198.06** | 80.00 | **118.06** | **80.00** |

---

## 3. よくある OOM シナリオと対処法

### 24 GB GPU で vLLM + Qwen3-32B INT4 が起動直後に OOM になるのはなぜですか？
- **8K コンテキスト**なら **20.22 GB** で 24 GB RTX 4090 に収まりますが、`--max-model-len 8192` を指定しないと vLLM がモデルのネイティブ上限（32K+）で事前確保するため **26.22 GB** に達し、起動時に OOM になります。
- **対処：** 24 GB GPU では `--max-model-len 8192 --gpu-memory-utilization 0.88` を指定するか、32 GB RTX 5090 / 48 GB L40S を利用します。

### Llama 3.3 70B INT4 が単一 48 GB L40S で 8K は動くのに 32K で落ちるのはなぜですか？
- **8K** は **40.56 GB**（余白 7.44 GB）ですが、**32K** では KV Cache が 4 倍の `10.00 GB` になり合計 **48.06 GB** と 48 GB をわずかに超過するためです。
- **対処：** `--max-model-len 16384` に制限する、FP8 KV（vLLM `--kv-cache-dtype fp8` / Ollama `OLLAMA_KV_CACHE_TYPE=q8_0`）を有効化する、または 80 GB GPU（A100 80GB / H100）へ移行します。

### Ollama で `num_ctx` を 32K 以上にすると急に遅くなるのはなぜですか？
- Ollama は VRAM を超えても即 OOM で停止せず、一部レイヤーをシステムメモリ/CPU に静默オフロードするためです。例として **Qwen3-14B INT4** は 32K で **13.77 GB**（24 GB に適合）ですが、128K では **28.77 GB** となり CPU へ溢れます。
- **対処：** `OLLAMA_FLASH_ATTENTION=1` と `OLLAMA_KV_CACHE_TYPE=q8_0` を有効化し、事前に [CloudGPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) で上限を確認してください。

---

## 4. CloudGPU で vLLM / Ollama をデプロイする

CloudGPU は **分単位課金（1 分から利用可能、インスタンス破棄と同時に課金停止）** です。最新料金は [/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)、リアルタイム在庫は [/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4) をご確認ください：
- [vLLM テンプレート](https://cloudgpu.app/templates/vllm?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [Ollama テンプレート](https://cloudgpu.app/templates/ollama?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*メンテナンス：**CloudGPU チーム**（`https://cloudgpu.app`）*
