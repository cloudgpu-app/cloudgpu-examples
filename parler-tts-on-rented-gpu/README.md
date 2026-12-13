# Running Parler-TTS on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Parler-TTS** (`parler-tts/parler-tts-mini-v1` and `parler-tts/parler-tts-large-v1`) for controllable text-to-speech generation using natural-language voice descriptions on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Parler-TTS models are lightweight enough to run comfortably on a single 16–24 GB GPU with `bf16` or `fp16`:

| Model | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `parler-tts/parler-tts-mini-v1` (~0.88B) | `bf16` / `fp16` | ~4–6 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `parler-tts/parler-tts-large-v1` (~2.3B) | `bf16` / `fp16` | ~8–12 GB | 24 GB+ GPU (e.g., RTX 4090 / A10G / L40S) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install git+https://github.com/huggingface/parler-tts.git soundfile
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Generate Speech (`run_parler_tts.py`)

Save the following script as `run_parler_tts.py`:

```python
import torch
import soundfile as sf
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

device = "cuda:0" if torch.cuda.is_available() else "cpu"
model_id = "parler-tts/parler-tts-large-v1"

model = ParlerTTSForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16
).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_id)

prompt = "Welcome to your GPU batch synthesis pipeline. This clip was generated on a rented NVIDIA GPU."
description = (
    "A clear female speaker with a warm, measured tone, speaking at a moderate pace "
    "in a quiet studio with very clean audio and no background noise."
)

input_ids = tokenizer(description, return_tensors="pt").input_ids.to(device)
prompt_input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

with torch.inference_mode():
    generation = model.generate(input_ids=input_ids, prompt_input_ids=prompt_input_ids)

audio_arr = generation.cpu().float().numpy().squeeze()
sf.write("parler_tts_out.wav", audio_arr, model.config.sampling_rate)
print("Saved parler_tts_out.wav")
```

Run it:

```bash
python3 run_parler_tts.py
```

---

## 4. Practical Tips for Rented GPUs

- **Batch narration jobs**: For long scripts, split by sentence, generate `.wav` chunks in a loop, and concatenate with `ffmpeg` or `soundfile` to keep peak VRAM flat.
- **Download outputs before destroying the instance**: Copy generated `.wav` files back via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
