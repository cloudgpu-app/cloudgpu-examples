# Running Chatterbox TTS on a Rented Cloud GPU

Generate expressive speech and zero-shot voice-cloned audio with **Chatterbox TTS** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

Chatterbox TTS is a ~500M-parameter model and runs smoothly on a single 8–16 GB CUDA GPU:

| Workload | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| Single-stream synthesis / voice cloning | ~3–5 GB | 8–16 GB+ |
| Batched narration / multi-worker synthesis | ~8–12 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Chatterbox TTS

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/chatterbox-env
source ~/chatterbox-env/bin/activate
pip install --upgrade pip
pip install chatterbox-tts torchaudio
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Synthesize Speech in Python

Save the following as `speak.py`:

```python
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

model = ChatterboxTTS.from_pretrained(device="cuda")

text = "CloudGPU lets you rent a CUDA GPU with per-minute billing that stops as soon as you destroy the instance."
wav = model.generate(text, exaggeration=0.5, cfg_weight=0.5)
ta.save("output.wav", wav, model.sr)
print("Saved output.wav")
```

Run it:

```bash
python3 speak.py
```

To use a reference voice clip (`ref.wav`, ~5–15 seconds of clean speech), pass `audio_prompt_path="ref.wav"` to `model.generate(...)`.

## 4. Clean Up When Done

Copy your generated audio back (`scp root@<instance-ip>:~/output.wav .`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
