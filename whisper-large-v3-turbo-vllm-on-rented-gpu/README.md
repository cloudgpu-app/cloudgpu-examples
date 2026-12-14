# Running Whisper Large v3 Turbo (vLLM) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through serving **Whisper Large v3 Turbo** (`distil-whisper/distil-large-v3`) as an OpenAI-compatible `/v1/audio/transcriptions` API using **vLLM** on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

`whisper-large-v3-turbo` (~809M parameters) uses very little VRAM, leaving plenty of headroom for concurrent audio transcription requests:

| Model / Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- |
| `distil-whisper/distil-large-v3` (`fp16` / `bf16`) | ~3–6 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and install vLLM with audio extras:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install "vllm[audio]>=0.7.2"
```

---

## 3. Start the vLLM Transcription Server

```bash
vllm serve distil-whisper/distil-large-v3 \
  --dtype float16 \
  --gpu-memory-utilization 0.85 \
  --host 0.0.0.0 \
  --port 8000
```

---

## 4. Call `/v1/audio/transcriptions`

Using `curl`:

```bash
curl -s http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model=distil-whisper/distil-large-v3"
```

Or using the Python `openai` SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

with open("sample.wav", "rb") as audio_file:
    transcript = client.audio.transcriptions.create(
        model="distil-whisper/distil-large-v3",
        file=audio_file,
    )

print(transcript.text)
```

---

## 5. Practical Tips for Rented GPUs

- **High-concurrency batch transcription**: Send parallel HTTP requests from a local script over an SSH tunnel (`ssh -L 8000:127.0.0.1:8000 user@<gpu-host>`) to keep the GPU saturated.
- **Stop billing when done**: Destroy the instance after your batch job finishes so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
