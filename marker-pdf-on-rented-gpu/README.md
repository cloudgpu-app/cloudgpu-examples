# Running Marker PDF (Surya GPU Pipeline) on a Rented Cloud GPU

Convert PDFs, papers, tables, and math equations into clean Markdown or JSON with **Marker** (`marker-pdf`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Batch Concurrency

Marker uses Surya vision/OCR models on CUDA (~3.5–5 GB VRAM per worker process), so a 16–24 GB GPU can run multiple parallel workers:

| Workers | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| 1 worker (`marker_single`) | ~4–5 GB | 8–16 GB+ |
| 3–4 parallel workers (`marker`) | ~14–18 GB | 24 GB |
| 6–8 parallel workers (`marker`) | ~28–36 GB | 48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install marker-pdf

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/marker-env
source ~/marker-env/bin/activate
pip install --upgrade pip
pip install marker-pdf
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Convert Single or Batch PDFs

Convert a single PDF to Markdown:

```bash
marker_single ./paper.pdf --output_dir ./markdown_out
```

Batch-convert a folder of PDFs using multiple GPU workers (adjust `--workers` to fit your GPU VRAM):

```bash
marker ./pdfs --output_dir ./markdown_out --workers 3
```

To emit structured JSON instead of Markdown:

```bash
marker_single ./paper.pdf --output_dir ./json_out --output_format json
```

## 4. Clean Up When Done

Copy your converted files back (`scp -r root@<instance-ip>:~/markdown_out ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
