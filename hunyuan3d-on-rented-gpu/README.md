# Running Hunyuan3D-2 (Image-to-3D Mesh + PBR Textures) on a Rented Cloud GPU

Generate textured 3D meshes (`.glb`) from a single image with **Hunyuan3D-2** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

Hunyuan3D-2 splits generation into shape synthesis (`Hunyuan3D-DiT`) and texture painting (`Hunyuan3D-Paint`):

| Pipeline | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| Shape-only (`Hunyuan3D-2` DiT) | ~6–8 GB | 16 GB+ |
| Shape + PBR Texture (`Hunyuan3D-2` + Paint) | ~16–20 GB | 24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Hunyuan3D-2

SSH into your CloudGPU instance and set up an isolated environment:

```bash
git clone https://github.com/Tencent/Hunyuan3D-2.git ~/Hunyuan3D-2
cd ~/Hunyuan3D-2
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Build the texture rasterizer extension (required for texture synthesis):

```bash
cd hy3dgen/texgen/custom_rasterizer
python3 setup.py install
cd ../../..
```

## 3. Generate a 3D GLB Asset in Python

Save the following as `gen_3d.py`:

```python
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline

shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
paint_pipe = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")

image_path = "assets/demo.png"
mesh = shape_pipe(image=image_path)[0]
mesh = paint_pipe(mesh, image=image_path)
mesh.export("hunyuan3d_output.glb")
print("Saved hunyuan3d_output.glb")
```

Run it:

```bash
python3 gen_3d.py
```

## 4. Clean Up When Done

Copy your exported `.glb` assets back (`scp root@<instance-ip>:~/Hunyuan3D-2/hunyuan3d_output.glb ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
