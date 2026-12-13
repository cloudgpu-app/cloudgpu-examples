# Running Ultralytics YOLO11 on a Rented NVIDIA GPU

> *Disclosure: We're the CloudGPU team. This guide works on any CUDA-capable Linux GPU machine (including a rented GPU on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)).*

This guide walks through running **Ultralytics YOLO11** (`yolo11n`, `yolo11m`, `yolo11x`) for GPU-accelerated training, fine-tuning, and batch inference (detection, segmentation, pose) on a rented NVIDIA GPU over SSH.

---

## 1. Quick VRAM Sizing

YOLO11 scales cleanly from lightweight inference to large-batch training:

| Task / Model | Precision | Typical VRAM | Recommended GPU Tier |
| :--- | :--- | :--- | :--- |
| `yolo11n` / `yolo11m` inference (640px) | `fp16` | ~1–3 GB | Any 16–24 GB GPU (e.g., L4 / RTX 4090 / A10G) |
| `yolo11l` / `yolo11x` training (batch 16–32, 640px) | `amp` (`fp16`) | ~12–20 GB | 24 GB+ GPU (e.g., RTX 4090 / A10G / L40S) |
| High-res training (1280px, large batch) | `amp` (`fp16`) | ~28–44 GB | 48 GB–80 GB (e.g., A6000 / L40S / A100) |

> Check current GPU availability and per-minute rates on the [CloudGPU pricing page](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed).

---

## 2. Environment Setup

SSH into your GPU instance and create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics
```

Verify CUDA is visible:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Train & Run Batch Inference

### Fine-tune on a custom dataset

```bash
yolo detect train \
  model=yolo11m.pt \
  data=dataset.yaml \
  epochs=50 \
  imgsz=640 \
  batch=32 \
  device=0 \
  amp=True
```

### Batch inference on a folder of images or videos

```bash
yolo detect predict \
  model=runs/detect/train/weights/best.pt \
  source=inputs/ \
  imgsz=640 \
  half=True \
  device=0 \
  save_txt=True
```

---

## 4. Practical Tips for Rented GPUs

- **Multi-GPU DDP training**: On multi-GPU instances, pass `device=0,1` (or `0,1,2,3`) to scale batch size linearly with PyTorch DDP.
- **Export weights before destroying**: Download `runs/detect/train/weights/best.pt` (or exported `.onnx` / `.engine`) via `scp` and destroy the instance when finished so per-minute billing stops immediately.

---

## Links

- Deploy a GPU instance: [cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples)
- Current GPU tiers & pricing: [cloudgpu.app/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)
