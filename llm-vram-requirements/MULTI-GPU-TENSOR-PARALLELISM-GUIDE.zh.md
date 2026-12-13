# 多卡张量并行（TP=2 / TP=4 / TP=8）显存切分与选型指南（2026）

[← 返回数据集 README（中文）](./README.zh.md) | [在线 GPU 显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4) | [多卡部署指南（中文）](./MULTI-GPU-GUIDE.zh.md) | [OOM 显存排障（中文）](./VRAM-OOM-TROUBLESHOOTING-GUIDE.zh.md)

我们是 **CloudGPU 团队**（`https://cloudgpu.app`）。当模型权重 + KV Cache + 运行时开销超过单张 GPU 显存时，**张量并行（Tensor Parallelism, TP）** 会将模型权重与 KV Cache 均匀切分到 `2×`、`4×` 或 `8×` 张 GPU 上，使每张卡仅承载约 `1/TP` 的权重与 KV Cache 以及本地运行时开销。

以下全部数据均直接来自我们的 **300 行多卡选型矩阵**（`open_llm_vram_multi_gpu.csv`，32K 上下文，并发 = 1），统一采用可复现公式：`总显存 = 模型权重 + KV Cache + 1.0 GB + 5% × 模型权重`。

---

## 1. 旗舰模型：TP=2 / TP=4 / TP=8 精确卡数矩阵（32K 上下文）

| 模型 | 精度 | 总显存 (GB) | RTX 4090 (24GB) | RTX 5090 (32GB) | L40S (48GB) | H100 (80GB) | H200 (141GB) | B200 (192GB) | 模型显存专页 |
|---|---|---|---|---|---|---|---|---|---|
| **Llama 3.3 70B Instruct** | FP16 / BF16 | **159.26** | 8× | 8× | 4× | 2× | 2× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | FP8 / INT8 | **85.13** | 4× | 4× | 2× | 2× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.3 70B Instruct** | INT4 / AWQ | **48.06** | 4× | 2× | 2× | 1× | 1× | 1× | [llama-3-3-70b](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP16 / BF16 | **500.38** | >8 | >8 | >8 | 8× | 4× | 4× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | FP8 / INT8 | **253.62** | >8 | 8× | 8× | 4× | 2× | 2× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Qwen3-235B-A22B (MoE)** | INT4 / AWQ | **130.25** | 8× | 8× | 4× | 2× | 1× | 1× | [qwen3-235b-a22b](https://cloudgpu.app/vram/qwen3-235b-a22b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP16 / BF16 | **867.25** | >8 | >8 | >8 | >8 | 8× | 8× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | FP8 / INT8 | **442.00** | >8 | >8 | >8 | 8× | 4× | 4× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **Llama 3.1 405B Instruct** | INT4 / AWQ | **229.38** | >8 | 8× | 8× | 4× | 2× | 2× | [llama-3-1-405b](https://cloudgpu.app/vram/llama-3-1-405b?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP16 / BF16 | **1,412.24** | >8 | >8 | >8 | >8 | >8 | 8× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | FP8 / INT8 | **707.69** | >8 | >8 | >8 | >8 | 8× | 4× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |
| **DeepSeek-R1 (671B MoE)** | INT4 / AWQ | **355.42** | >8 | >8 | 8× | 8× | 4× | 2× | [deepseek-r1](https://cloudgpu.app/vram/deepseek-r1?utm_source=dataset&utm_medium=github&utm_campaign=v4) |

---

## 2. 张量并行（TP）工程实用规则

1. **优先选择 2 的幂次卡数（`2`、`4`、`8`）**：注意力头数（尤其是 GQA 的 KV 头数）必须能被 `tensor_parallel_size` 整除。主流 70B–671B 开源模型普遍使用 8 个 KV 头，因此 `TP=2`、`TP=4`、`TP=8` 都能整齐切分。
2. **预留每卡并发余量**：将 `159.26 GB` 模型切分到 `2× 80 GB` 显卡上时，剩余并发显存空间非常紧张；当总显存占用接近 90% 时，建议同时开启 `--kv-cache-dtype fp8`。
3. **vLLM 与 SGLang 启动示例**：
   ```bash
   # vLLM：在 4x H100 80GB 上以 TP=4 启动 Qwen3-235B-A22B FP8
   vllm serve Qwen/Qwen3-235B-A22B-FP8 \
     --tensor-parallel-size 4 \
     --max-model-len 32768 \
     --kv-cache-dtype fp8

   # SGLang：在 8x H200 141GB 上以 TP=8 启动 DeepSeek-R1 FP8
   python3 -m sglang.launch_server \
     --model-path deepseek-ai/DeepSeek-R1 \
     --tp 8 \
     --context-length 32768
   ```

---

## 3. 规划您的多卡 GPU 部署

- **在线 GPU 显存计算器（支持中文等 6 种语言）：** [https://cloudgpu.app/zh/gpu-vram-calculator](https://cloudgpu.app/zh/gpu-vram-calculator?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **GPU 租赁档位：** [RTX 4090 (24GB)](https://cloudgpu.app/zh/rent-rtx-4090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [RTX 5090 (32GB)](https://cloudgpu.app/zh/rent-rtx-5090?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [L40S (48GB)](https://cloudgpu.app/zh/rent-l40s?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [A100 80GB](https://cloudgpu.app/zh/rent-a100-80gb?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H100 (80GB)](https://cloudgpu.app/zh/rent-h100?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [H200 (141GB)](https://cloudgpu.app/zh/rent-h200?utm_source=dataset&utm_medium=github&utm_campaign=v4) · [B200 (192GB)](https://cloudgpu.app/zh/rent-b200?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **计费说明（按分钟计费，1 分钟起，销毁即停止计费，实时价格见官网）：** [https://cloudgpu.app/zh/pricing](https://cloudgpu.app/zh/pricing?utm_source=dataset&utm_medium=github&utm_campaign=v4)
- **实时可用显卡：** [https://cloudgpu.app/zh/deploy](https://cloudgpu.app/zh/deploy?utm_source=dataset&utm_medium=github&utm_campaign=v4)

*由 **CloudGPU 团队**（`https://cloudgpu.app`）维护。*
