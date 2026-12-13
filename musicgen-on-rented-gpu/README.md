# Running MusicGen (Transformers) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **MusicGen** (`facebook/musicgen-small`, `musicgen-medium`, `musicgen-large`) for text-to-music generation using Hugging Face `transformers` on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

MusicGen models generate stereo or mono audio clips from text prompts. Memory usage depends on model size and batch size:

| Model | Precision | Typical VRAM (Batch 1–4) | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `facebook/musicgen-small` (300M) | `fp16` | ~2–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `facebook/musicgen-medium` (1.5B) | `fp16` | ~6–10 GB | 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `facebook/musicgen-large` (3.3B) | `fp16` | ~12–18 GB | 24 GB+ GPU (e.g., RTX 4090 / A10G / L40S) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create a clean Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.45.0" accelerate scipy
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Generate Music (`run_musicgen.py`)

Save the following script as `run_musicgen.py`:

```python
import scipy.io.wavfile
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "facebook/musicgen-large"

processor = AutoProcessor.from_pretrained(model_id)
model = MusicgenForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.float16
).to(device)

prompts = [
    "upbeat lo-fi hip hop beat with warm Rhodes electric piano, vinyl crackle, and mellow bassline",
    "ambient synthwave soundtrack with lush analog pads and a steady arpeggiated pulse",
]

inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)

# ~256 tokens ≈ 5 seconds of audio; 512 tokens ≈ 10 seconds
with torch.inference_mode():
    audio_values = model.generate(**inputs, max_new_tokens=512)

sampling_rate = model.config.audio_encoder.sampling_rate
for i, audio in enumerate(audio_values):
    out_path = f"musicgen_out_{i}.wav"
    scipy.io.wavfile.write(out_path, rate=sampling_rate, data=audio[0].cpu().float().numpy())
    print(f"Saved {out_path}")
```

Run it:

```bash
python3 run_musicgen.py
```

---

## 4. Practical Tips for Rented GPUs

- **Batch multiple prompts**: Passing a list of prompts in `processor(text=prompts, padding=True, ...)` utilizes GPU parallelism much better than generating one clip at a time.
- **Download outputs before destroying the instance**: Copy generated `.wav` files back via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
