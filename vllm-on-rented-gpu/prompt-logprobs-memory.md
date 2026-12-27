# Validating prompt log probabilities on a memory-constrained vLLM server

We are the CloudGPU team. This runbook helps you tell whether a vLLM instance that serves ordinary completions can also score long prompts under your expected concurrency.

## Preflight

Record the vLLM version or image digest, model revision, GPU, and serving arguments. Use an isolated endpoint with synthetic text. On an existing GPU, check memory before and during each run:

```sh
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv -l 1
```

Keep the model, context limit and request fixture constant across runs. Use prompts representative of production token lengths and keep the prompt plus output budget within the configured context limit.

## Compare three request profiles

1. Send one long prompt with ordinary generation and a small output budget.
2. Send exactly the same prompt and output budget with prompt log probabilities enabled. In the vLLM Python API, set `SamplingParams(max_tokens=16, prompt_logprobs=5)`. For chat API clients, confirm your server version exposes the `prompt_logprobs` extension and inspect the response.
3. Repeat both cases at your target parallelism. Start one short generation before submitting the long prompts so that decode and prefill can overlap. Record failures, time to first token, served concurrency and the server's startup memory messages.

GPU polling samples can miss short allocation spikes. Keep the server stack trace and allocator report for any OOM, along with the arguments and request profile that triggered it.

## Change one setting at a time

- OOM during initialization: separate weight loading, KV-cache sizing and CUDA graph capture in the logs. If capture is the failing stage, an eager-mode comparison with `--enforce-eager` can isolate it. Recheck throughput before relying on eager execution.
- Plain completions pass but scoring fails: hold context length and request count constant, then try reducing `--max-num-batched-tokens` with chunked prefill enabled. Confirm the new value is supported by your version and applicable to the model. Recheck latency and count successful scoring requests.
- Single requests pass but concurrent scoring fails: cap admission for scoring separately from ordinary completions. Keep the same fixture and find the highest concurrency that passes repeatedly. Treat queue wait time as part of the latency budget.
- A mixed prefill/decode warmup warning appears: save the exact warning and any activation-reserve estimate with your report. [vLLM issue #77869](https://github.com/vllm-project/vllm/issues/77869) documents one version-specific instance that also occurs in eager mode. Use the earlier A/B runs to distinguish it from a graph capture failure.

Use [vLLM memory documentation](https://docs.vllm.ai/en/latest/configuration/conserving_memory/) for supported settings. The [CloudGPU VRAM calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) can help screen candidate GPUs by model and context. Confirm scoring capacity separately with the workload above. The steps are a diagnostic procedure and no GPU benchmark was run for this guide.
