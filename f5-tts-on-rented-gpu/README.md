# Running F5-TTS on a Rented Cloud GPU

Run **F5-TTS** (flow-matching zero-shot voice cloning and speech synthesis) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

F5-TTS is compact (~335M parameters) and runs smoothly on a single 8–16 GB CUDA GPU:

| Workload | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| Single-stream zero-shot voice cloning | ~3–5 GB | 8–16 GB+ |
| Batched narration / long-form synthesis | ~8–10 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install F5-TTS

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/f5tts-env
source ~/f5tts-env/bin/activate
pip install --upgrade pip
pip install f5-tts
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Run Inference (CLI or Gradio UI)

Synthesize speech from a short reference clip (`ref.wav`, ~5–12 seconds) and its transcript:

```bash
f5-tts_infer-cli \
  --model F5TTS_v1_Base \
  --ref_audio ref.wav \
  --ref_text "The exact transcript of your reference audio clip." \
  --gen_text "This audio was synthesized on a per-minute rented CloudGPU instance." \
  --output_dir ./outputs
```

Or launch the Gradio UI on localhost and forward port `7860` over SSH (`ssh -N -L 7860:127.0.0.1:7860 root@<instance-ip>`):

```bash
f5-tts_infer-gradio --host 127.0.0.1 --port 7860
```

## 4. Clean Up When Done

Copy your generated audio back (`scp -r root@<instance-ip>:~/outputs ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
