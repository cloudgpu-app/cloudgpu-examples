# Running WhisperX (Word-Level Timestamps & Diarization) on a Rented Cloud GPU

Transcribe audio with word-level alignment and speaker diarization using **WhisperX** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

WhisperX combines faster-whisper (`large-v3` / `large-v3-turbo`), wav2vec2 forced alignment, and optional `pyannote` speaker diarization:

| Configuration | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| `large-v3-turbo` + alignment (`batch_size=16`) | ~6–8 GB | 16 GB+ |
| `large-v3` + alignment + `pyannote` diarization | ~10–14 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install WhisperX

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/whisperx-env
source ~/whisperx-env/bin/activate
pip install --upgrade pip
pip install whisperx
```

Verify CUDA visibility:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Run Transcription + Word Alignment (+ Optional Diarization)

Basic transcription with word-level timestamps (`srt`, `vtt`, `json`, `txt`):

```bash
whisperx sample.mp3 \
  --model large-v3-turbo \
  --compute_type float16 \
  --batch_size 16 \
  --output_dir ./transcripts
```

To enable speaker diarization, accept the gated `pyannote/speaker-diarization-3.1` model license on Hugging Face and pass your token via environment variable:

```bash
export HF_TOKEN="hf_..."
whisperx sample.mp3 \
  --model large-v3-turbo \
  --compute_type float16 \
  --batch_size 16 \
  --diarize \
  --hf_token "$HF_TOKEN" \
  --output_dir ./transcripts
```

## 4. Clean Up When Done

Copy your transcripts back (`scp -r root@<instance-ip>:~/transcripts ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
