# Running ComfyUI on a Rented Cloud GPU

Run **ComfyUI** for image and video generation workflows on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?template=comfyui&utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Workflow & VRAM

| Workflow / Model | Precision | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| SDXL / Pony / Illustrious | FP16 | ~8–10 GB | 16–24 GB |
| FLUX.1 Dev / Schnell | FP8 / NF4 | ~12–16 GB | 24 GB |
| FLUX.1 Dev (full BF16 + ControlNet) | BF16 | ~24–32 GB | 48 GB |
| Wan 2.2 / HunyuanVideo / LTX | FP8 / BF16 | ~18–40 GB | 24–48 GB+ |

Check current GPU availability on [CloudGPU Deploy (ComfyUI template)](https://cloudgpu.app/deploy?template=comfyui&utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install & Launch ComfyUI (Manual Setup)

If you start from a base PyTorch/CUDA image instead of the prebuilt ComfyUI template, SSH into your instance and run:

```bash
git clone https://github.com/comfyanonymous/ComfyUI.git ~/ComfyUI
cd ~/ComfyUI
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Start ComfyUI listening on localhost port `8188`:

```bash
python3 main.py --listen 127.0.0.1 --port 8188
```

## 3. Access the UI Securely via SSH Tunnel

Forward port `8188` from your local machine so the ComfyUI interface is never exposed unauthenticated on the public internet:

```bash
ssh -N -L 8188:127.0.0.1:8188 root@<instance-ip>
```

Then open `http://127.0.0.1:8188` in your local browser.

## 4. Download Checkpoints & Copy Outputs

Download weights directly inside the instance using `huggingface-cli`:

```bash
huggingface-cli download <org>/<repo> <filename> --local-dir ~/ComfyUI/models/checkpoints
```

Copy generated images or videos back to your local machine before destroying the instance:

```bash
scp -r root@<instance-ip>:~/ComfyUI/output ./comfyui-output
```

## 5. Clean Up When Done

Instance storage is erased on termination. Once you have copied your outputs, destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
