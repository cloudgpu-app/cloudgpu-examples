# Running pyannote.audio Speaker Diarization on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **pyannote/speaker-diarization-3.1** on a rented NVIDIA GPU over SSH to identify who spoke when in meetings, interviews, or podcasts.

---

## 1. Quick VRAM Sizing

`pyannote/speaker-diarization-3.1` is very lightweight in VRAM and runs significantly faster on GPU than CPU for multi-hour recordings:

| Pipeline | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `pyannote/speaker-diarization-3.1` | `fp32` | ~2–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install pyannote.audio soundfile
```

Accept the model terms on Hugging Face (`pyannote/segmentation-3.0` and `pyannote/speaker-diarization-3.1`) and export your token:

```bash
export HF_TOKEN="hf_your_token_here"
```

---

## 3. Run Speaker Diarization (`run_diarization.py`)

Save the following script as `run_diarization.py`:

```python
import json
import os
import torch
from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=os.environ["HF_TOKEN"],
)
pipeline.to(torch.device("cuda"))

diarization = pipeline("meeting.wav")

segments = []
for turn, _, speaker in diarization.itertracks(yield_label=True):
    segments.append({
        "start": round(turn.start, 2),
        "end": round(turn.end, 2),
        "speaker": speaker,
    })

with open("diarization.json", "w", encoding="utf-8") as f:
    json.dump(segments, f, indent=2)

print(f"Wrote {len(segments)} speaker turns to diarization.json")
```

Run it:

```bash
python3 run_diarization.py
```

---

## 4. Practical Tips for Rented GPUs

- **Combine with Whisper**: Pair `pyannote/speaker-diarization-3.1` with [faster-whisper](../faster-whisper-on-rented-gpu/README.md) or [WhisperX](../whisperx-on-rented-gpu/README.md) on the same 16–24 GB GPU to produce speaker-attributed transcripts in one pass.
- **Stop billing when done**: Download `diarization.json` via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
