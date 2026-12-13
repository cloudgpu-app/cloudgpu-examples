# Running Orpheus TTS (vLLM) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Orpheus TTS 3B** (`canopylabs/orpheus-3b-0.1-ft`) with **vLLM** for expressive, low-latency text-to-speech synthesis on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Orpheus 3B is a Llama-3-based 3B speech language model paired with a SNAC audio decoder, fitting easily on a single 16–24 GB GPU:

| Model / Precision | Typical VRAM (LLM + SNAC decoder) | Recommended GPU Tier |
| :--- | :--- | :--- |
| `canopylabs/orpheus-3b-0.1-ft` (`bf16`) | ~8–12 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install orpheus-speech vllm
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Generate Speech (`run_orpheus.py`)

Save the following script as `run_orpheus.py`:

```python
import wave
from orpheus_tts import OrpheusModel

model = OrpheusModel(model_name="canopylabs/orpheus-3b-0.1-ft")

prompt = (
    "Hey everyone, welcome back to the build log. "
    "Today we are benchmarking speech synthesis throughput on a rented NVIDIA GPU."
)

syn_tokens = model.generate_speech(
    prompt=prompt,
    voice="tara",  # voices: tara, leah, jess, leo, dan, mia, zac, zoe
)

with wave.open("orpheus_output.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(24000)
    for audio_chunk in syn_tokens:
        wf.writeframes(audio_chunk)

print("Saved orpheus_output.wav")
```

Run it:

```bash
python3 run_orpheus.py
```

---

## 4. Practical Tips for Rented GPUs

- **High-throughput batch narration**: Keep the `OrpheusModel` instance loaded in VRAM and iterate through your script lines in a single process to avoid reloading weights per clip.
- **Download outputs before destroying the instance**: Copy `.wav` files back with `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
