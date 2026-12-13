# Running Kokoro TTS (Kokoro-FastAPI) on a Rented Cloud GPU

Serve high-throughput text-to-speech with **Kokoro-82M** via **Kokoro-FastAPI** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, an OpenAI-compatible `/v1/audio/speech` endpoint, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

Kokoro-82M is lightweight (~82M parameters), so a single entry-level CUDA GPU easily handles real-time and batched audio generation:

| Workload | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| Single-stream Kokoro-82M TTS | ~1.5–2.5 GB | 8 GB+ |
| High-concurrency / batch audiobook synthesis | ~4–6 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Launch Kokoro-FastAPI with Docker (CUDA)

SSH into your CloudGPU instance and start the CUDA container on port `8880`:

```bash
docker run --gpus all -p 8880:8880 \
  ghcr.io/remsky/kokoro-fastapi-gpu:latest
```

Verify the server is listening:

```bash
curl -sS http://127.0.0.1:8880/v1/audio/voices
```

## 3. Generate Speech via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -L 8880:127.0.0.1:8880 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="not-needed")

with client.audio.speech.with_streaming_response.create(
    model="kokoro",
    voice="af_bella",
    input="Hello from Kokoro TTS running on a per-minute rented CloudGPU instance.",
) as response:
    response.stream_to_file("output.mp3")

print("Saved output.mp3")
```

## 4. Clean Up When Done

Copy your generated audio files back (`scp root@<instance-ip>:~/output.mp3 .`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
