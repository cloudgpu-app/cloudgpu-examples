# llama.cpp (`llama-server`) Multimodal Vision (`--mmproj`) on a Rented GPU

We're the CloudGPU team. This guide shows how to serve a GGUF vision-language model with `llama-server` and its matching multimodal projector (`--mmproj`) on a rented GPU instance via the OpenAI-compatible Chat Completions API.

> Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see /pricing).

## 1. Build `llama-server` with CUDA

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

## 2. Launch `llama-server` with `--mmproj`

Download both the main GGUF checkpoint (`-m`) and its matching `mmproj-*.gguf` vision projector (`--mmproj`) from the same model release, then launch:

```bash
./build/bin/llama-server \
  -m /path/to/vlm-model-Q4_K_M.gguf \
  --mmproj /path/to/mmproj-model-f16.gguf \
  -ngl 99 \
  -fa on \
  -c 16384 \
  --host 0.0.0.0 \
  --port 8080
```

> Use `-c 16384` or higher when sending high-resolution images, since image patches expand into hundreds or thousands of context tokens.

## 3. Send a local image as base64 (Python / OpenAI SDK)

```python
import base64
from pathlib import Path
from openai import OpenAI

image_b64 = base64.b64encode(Path("sample.png").read_bytes()).decode("utf-8")

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="vlm-gguf",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "List the key elements in this screenshot."},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        }
    ],
    max_tokens=300,
)
print(resp.choices[0].message.content)
```

## 4. VRAM sizing tip

Keep the `mmproj` file in `f16` or `bf16` for best OCR/diagram accuracy—it is typically much smaller than the language backbone. To estimate total VRAM before picking a GPU, see [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## Cleanup

Destroy the instance when finished so billing stops (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
