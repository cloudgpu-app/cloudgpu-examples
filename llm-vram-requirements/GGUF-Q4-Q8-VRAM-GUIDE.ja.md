# Ollama / llama.cpp 向け GGUF Q4・Q8・FP16 VRAM ガイド（2026）

[← 日本語 README に戻る](./README.ja.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [量子化 VRAM ガイド](./QUANTIZATION-VRAM-GUIDE.ja.md) | [vLLM / Ollama / SGLang 選定](./VLLM-OLLAMA-SGLANG-SIZING.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。**Ollama** および **llama.cpp** において、**Q4**（4-bit GGUF、例：`Q4_K_M`）は FP16 比でモデル重みの VRAM を約 75% 削減し、**Q8**（8-bit GGUF、`Q8_0`）は FP16 に近い品質を保ちながら約 50% 削減します。以下の数値はすべて当社の **100 モデルオープンウェイトデータセット**（`open_llm_vram_dataset.csv`、単一同時実行、`合計 VRAM = モデル重み + KV Cache + 1.0 GB + 5% × モデル重み`）に基づいています。

---

## 1. Q4 / Q8 / FP16 VRAM 要件比較（8K・32K コンテキスト）

| モデル | Q4 (4-bit) 8K (GB) | Q4 (4-bit) 32K (GB) | Q8 (8-bit) 8K (GB) | Q8 (8-bit) 32K (GB) | FP16 8K (GB) | 推奨単一 GPU（Q4 / Q8） | 専用 VRAM ページ |
|---|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | **6.22** | **9.22** | 10.43 | 13.43 | 18.86 | 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [llama-3-1-8b](https://cloudgpu.app/vram/llama-3-1-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-8B** | **6.43** | **9.80** | 10.73 | 14.11 | 19.34 | 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-8b](https://cloudgpu.app/vram/qwen3-8b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-14B** | **10.02** | **13.77** | 17.79 | 21.54 | 33.33 | 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)） | [qwen3-14b](https://cloudgpu.app/vram/qwen3-14b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Gemma 3 27B** | **19.26** | **30.88** | 33.64 | 45.27 | 62.41 | 24GB（Q4 8K）/ 32GB（Q4 32K）/ 48GB（Q8） | [gemma-3-27b](https://cloudgpu.app/vram/gemma-3-27b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-32B** | **20.22** | **26.22** | 37.44 | 43.44 | 71.88 | 24GB（Q4 8K）/ 32GB（Q4 32K）/ 48GB（Q8） | [qwen3-32b](https://cloudgpu.app/vram/qwen3-32b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B** | **40.56** | **48.06** | 77.63 | 85.13 | 151.76 | 48GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)、Q4 8K）/ 80GB（[H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)、Q8 8K） | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. Ollama / llama.cpp 実践サイジングのポイント

- **Ollama の `num_ctx` 設定に注意：** コンテキストを 8K から 32K に増やすと、Q4 で **Gemma 3 27B** は **+11.62 GB**（`19.26 → 30.88 GB`）、**Qwen3-32B** は **+6.00 GB**（`20.22 → 26.22 GB`）増加し、いずれも 24GB（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）から 32GB（[RTX 5090](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）帯へ移行します。
- **上限付近では KV Cache 量子化を有効化：** `OLLAMA_KV_CACHE_TYPE=q8_0`（または `llama-server` の `-ctk q8_0 -ctv q8_0`）を指定すると KV Cache の VRAM が半減し、**Llama 3.3 70B Q4 32K** を単一 **48 GB（[L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4)）** 内に収められます。

---

## 3. 任意のモデルを確認してデプロイ

- **オンライン GPU VRAM 計算機（日本語を含む 6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金体系（分単位課金・1 分から利用可能・インスタンス破棄と同時に課金停止）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）が管理しています。*
