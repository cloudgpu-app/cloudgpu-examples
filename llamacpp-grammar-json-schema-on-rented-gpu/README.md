# llama.cpp (`llama-server`) JSON Schema & GBNF Grammar Outputs on a Rented GPU

We're the CloudGPU team. This guide shows how to enforce structured JSON Schema outputs and custom GBNF grammars in `llama-server` on a rented GPU instance via the OpenAI-compatible API.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Launch `llama-server` on a rented GPU

```bash
./build/bin/llama-server \
  -m /path/to/model-Q4_K_M.gguf \
  -ngl 99 \
  -fa on \
  -c 16384 \
  --host 0.0.0.0 \
  --port 8080
```

## 2. Enforce JSON Schema via OpenAI-compatible `response_format`

`llama-server` compiles the JSON Schema into a token-level grammar mask so every generated token conforms to the schema:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-gguf",
    "messages": [
      {"role": "user", "content": "Extract name, gpu_count, and status from: Node gpu-07 has 4 GPUs and is healthy."}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "node_status",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "gpu_count": {"type": "integer"},
            "status": {"type": "string", "enum": ["healthy", "degraded", "offline"]}
          },
          "required": ["name", "gpu_count", "status"],
          "additionalProperties": false
        }
      }
    },
    "temperature": 0.0
  }'
```

## 3. Use a custom GBNF grammar (native `/completion` endpoint)

For non-JSON formats (such as SQL, CSV, or fixed-choice labels), pass a `grammar` string directly to `/completion`:

```bash
curl http://127.0.0.1:8080/completion \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Classify the sentiment of \"Great throughput on this batch job.\" as positive, neutral, or negative:\n",
    "grammar": "root ::= \"positive\" | \"neutral\" | \"negative\"",
    "n_predict": 8,
    "temperature": 0.0
  }'
```

## 4. Practical tips

- Keep `temperature` at `0.0`–`0.2` when extracting structured fields so grammar masking doesn't fight high-entropy sampling.
- Always set `additionalProperties: false` and `required` fields in your JSON Schema to prevent stray keys.

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
