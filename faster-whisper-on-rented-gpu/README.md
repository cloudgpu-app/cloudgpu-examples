# Running faster-whisper on a Rented Cloud GPU

Transcribe audio and video at high throughput with **faster-whisper** (CTranslate2 CUDA backend) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Model Size & Compute Type

`faster-whisper` uses CTranslate2 with `float16` or `int8_float16` quantization, so even `large-v3` fits comfortably on a single entry-level GPU:

| Model | Compute Type | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| `medium` | `float16` | ~2.5 GB | 8 GB+ |
| `large-v3` | `float16` | ~4.5 GB | 8–16 GB+ |
| `large-v3-turbo` | `float16` | ~3.0 GB | 8–16 GB+ |
| `large-v3` (batched, batch_size=16) | `float16` | ~8–10 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install faster-whisper

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/whisper-env
source ~/whisper-env/bin/activate
pip install --upgrade pip
pip install faster-whisper
```

Verify CUDA visibility:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Run Batched GPU Transcription

Save the following as `transcribe.py`:

```python
import sys
from faster_whisper import WhisperModel, BatchedInferencePipeline

audio_path = sys.argv[1]

model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
batched_model = BatchedInferencePipeline(model=model)

segments, info = batched_model.transcribe(
    audio_path,
    batch_size=16,
    vad_filter=True,
)

print(f"Detected language: {info.language} (probability {info.language_probability:.2f})")
for segment in segments:
    print(f"[{segment.start:7.2f}s -> {segment.end:7.2f}s] {segment.text}")
```

Run it on an audio or video file:

```bash
python3 transcribe.py sample.mp3
```

> Use `compute_type="int8_float16"` to reduce VRAM usage further when running multiple worker processes in parallel on one GPU.

## 4. Clean Up When Done

Copy your transcripts back (`scp root@<instance-ip>:~/output.srt .`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
