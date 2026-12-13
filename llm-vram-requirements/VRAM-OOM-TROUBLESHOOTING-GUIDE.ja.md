# LLM 推論・ファインチューニング向け CUDA OOM（メモリ不足）トラブルシューティング & パラメータ調整ガイド（2026）

[← データセット README（日本語）へ戻る](./README.ja.md) | [English](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md) | [简体中文](./VRAM-OOM-TROUBLESHOOTING-GUIDE.zh.md) | [オンライン GPU VRAM 計算機](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [KV Cache / FP8 KV（日本語）](./KV-CACHE-VRAM-GUIDE.ja.md) | [vLLM/Ollama/SGLang（日本語）](./VLLM-OLLAMA-SGLANG-SIZING.ja.md)

私たちは **CloudGPU チーム**（`https://cloudgpu.app`）です。`torch.cuda.OutOfMemoryError` や vLLM の `No available memory for the cache blocks` の大半は、**デフォルトの最大コンテキスト長が大きすぎる**、**並列実行時の FP16 KV Cache 膨張**、**重み精度が高すぎる**、または **マルチ GPU テンソル並列の未設定** の 4 つの原因に集約されます。

以下の数値はすべて **100 モデル公開データセット**（`open_llm_vram_dataset.csv`）から算出しています（`合計 VRAM = 重み + KV Cache + 1.0 GB + 5% × 重み`）。

---

## 1. OOM 症状 → 原因 → 即時対処マトリクス

| エラー / 症状 | 主な原因 | 即効性のあるフラグ / 設定修正 | GPU ティアを上げる目安 |
|---|---|---|---|
| モデル読み込み直後に `CUDA out of memory` | 重み + ランタイム負荷が単一 GPU を超過（例：Llama 3.3 70B FP8 ベース **75.13 GB** は 48 GB カードに収まらない） | FP16 → FP8/INT8 または INT4/AWQ/GPTQ に変更（`--quantization awq_marlin` / `fp8`） | INT4 でも単一 GPU を超える場合（例：DeepSeek-R1 INT4 = **353.81 GB** → 8× 48GB / 8× 80GB） |
| vLLM で `max seq len (131072) is larger than the maximum number of tokens that can be stored in KV cache` | デフォルトの `--max-model-len` が 24 GB–48 GB カードで 128K KV Cache を確保しようとする | `--max-model-len 16384` または `32768` に制限し、`--kv-cache-dtype fp8` を有効化 | 本番で 128K フルコンテキストが必須な場合（例：Gemma 3 27B INT4 128K = **77.39 GB** → [80 GB A100/H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4)） |
| 1 ユーザーは正常だが 3–4 並列で OOM | 同時実行数に比例して KV Cache が増加（例：Qwen3-14B INT4・32K・4 並列で FP16 KV は **28.77 GB**） | `--kv-cache-dtype fp8` を有効化（Qwen3-14B は **18.77 GB** に減少）、`--max-num-seqs` を抑制、`--gpu-memory-utilization 0.90` を設定 | FP8 KV でも目標並列数を満たせない場合 → 24 GB から [48 GB L40S](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) または [80 GB H100](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) へ |
| QLoRA / LoRA ファインチューニング中に OOM | `micro_batch_size` や `seq_len` が大きい、または勾配チェックポイントが無効 | `gradient_checkpointing=True`、`per_device_train_batch_size=1`、`optim="paged_adamw_8bit"`、FlashAttention-2 を設定 | 70B–72B QLoRA は ~46–56 GB → [80 GB A100/H100](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4)；BF16 LoRA 70B はマルチ GPU 必須 |

---

## 2. ハードウェアを変えずに OOM を防ぐ推論エンジン設定

### vLLM
```bash
vllm serve <model_id> \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 4
```
- **効果：** `--kv-cache-dtype fp8` により KV Cache の VRAM 消費が **50% 削減** されます（例：Llama 3.3 70B 128K は **78.06 GB → 58.06 GB**、Qwen3-14B 32K・4 並列は **28.77 GB → 18.77 GB**）。

### SGLang
```bash
python3 -m sglang.launch_server \
  --model-path <model_id> \
  --context-length 32768 \
  --kv-cache-dtype fp8_e5m2 \
  --mem-fraction-static 0.88
```

### Ollama
```bash
OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_NUM_PARALLEL=2 \
ollama serve
```
- **効果：** `OLLAMA_FLASH_ATTENTION=1` + `OLLAMA_KV_CACHE_TYPE=q8_0` で KV Cache を FP16 比で半減でき、24 GB GPU（[RTX 4090](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4)）での CPU オフロードによる速度低下を防ぎます。

---

## 3. デプロイ前に正確な VRAM 余力を確認

- **オンライン GPU VRAM 計算機（6 言語対応）：** [https://cloudgpu.app/ja/gpu-vram-calculator](https://cloudgpu.app/ja/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU ティア別レンタル：** [RTX 4090 (24GB)](https://cloudgpu.app/ja/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/ja/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/ja/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/ja/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/ja/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/ja/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/ja/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **料金（分単位課金・最小 1 分・インスタンス削除で課金停止 — 最新料金は料金ページ参照）：** [https://cloudgpu.app/ja/pricing](https://cloudgpu.app/ja/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **リアルタイム GPU 在庫：** [https://cloudgpu.app/ja/deploy](https://cloudgpu.app/ja/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

***CloudGPU チーム**（`https://cloudgpu.app`）が保守しています。*
