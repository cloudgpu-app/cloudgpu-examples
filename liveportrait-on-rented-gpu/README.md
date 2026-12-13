# Running LivePortrait on a Rented Cloud GPU

Animate portraits and videos with **LivePortrait** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

LivePortrait is lightweight and runs comfortably on a single 8–16 GB CUDA GPU:

| Workload | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| Image-to-video portrait animation | ~4–6 GB | 8–16 GB+ |
| High-resolution video-to-video retargeting | ~8–12 GB | 16–24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install LivePortrait & Download Weights

SSH into your CloudGPU instance and set up the environment:

```bash
git clone https://github.com/KwaiVGI/LivePortrait.git ~/LivePortrait
cd ~/LivePortrait
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install huggingface_hub
```

Download the pretrained weights into `./pretrained_weights`:

```bash
huggingface-cli download KwaiVGI/LivePortrait \
  --local-dir pretrained_weights \
  --exclude "*.git*" "README.md" "docs"
```

## 3. Run Inference (CLI or Gradio UI)

Run headless CLI inference:

```bash
python3 inference.py \
  -s assets/examples/source/s9.jpg \
  -d assets/examples/driving/d0.mp4 \
  --output_dir ./animations
```

Or launch the Gradio UI on localhost and forward port `8890` over SSH (`ssh -N -L 8890:127.0.0.1:8890 root@<instance-ip>`):

```bash
python3 app.py --server_port 8890 --server_name 127.0.0.1
```

## 4. Clean Up When Done

Copy your rendered clips back (`scp -r root@<instance-ip>:~/LivePortrait/animations ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
