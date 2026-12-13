# Running Demucs (Audio Stem Separation) on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Demucs v4** (`htdemucs`, `htdemucs_ft`, `htdemucs_6s`) for GPU-accelerated music and audio stem separation (vocals, drums, bass, guitar, piano, other) on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

Demucs processes long audio tracks in overlapping segments, keeping VRAM low even for full-length albums or podcasts:

| Model | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `htdemucs` (4 stems) | `fp32` | ~2–4 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `htdemucs_ft` / `htdemucs_6s` (fine-tuned / 6 stems) | `fp32` | ~3–6 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install demucs soundfile
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Separate Stems on GPU

### Single track (vocals vs. instrumental)

```bash
demucs -n htdemucs --two-stems=vocals -d cuda -o separated track.wav
```

### Batch folder (4 stems: vocals, drums, bass, other)

```bash
demucs -n htdemucs_ft -d cuda --shifts 2 -o separated audio_dir/*.mp3
```

Outputs are written to `separated/<model_name>/<track_name>/{vocals,drums,bass,other}.wav`.

---

## 4. Practical Tips for Rented GPUs

- **Pre-processing for ASR / voice cloning**: Running `--two-stems=vocals` before [WhisperX](../whisperx-on-rented-gpu/README.md) or [F5-TTS](../f5-tts-on-rented-gpu/README.md) cleanly strips background music on the same GPU instance.
- **Stop billing when done**: Download your `separated/` stems via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
