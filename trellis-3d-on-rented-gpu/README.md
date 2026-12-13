# Running TRELLIS (Image-to-3D GLB & Gaussian Splatting) on a Rented Cloud GPU

Generate textured 3D meshes (`.glb`) and 3D Gaussian splats from a single image with **TRELLIS** (`TRELLIS-image-large`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

TRELLIS uses sparse 3D transformers plus DINOv2 and mesh/Gaussian decoders:

| Pipeline | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| `TRELLIS-image-large` (single image -> GLB + Gaussians) | ~12–16 GB | 24 GB |
| Multi-image conditioning / high-res texture baking | ~18–22 GB | 24–48 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install TRELLIS

SSH into your CloudGPU instance and clone the repository with submodules:

```bash
git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git ~/TRELLIS
cd ~/TRELLIS
bash setup.sh --new-env --basic --xformers --flash-attn --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast
```

Activate the environment and verify CUDA:

```bash
conda activate trellis
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Generate a 3D GLB Asset from an Image

Save the following as `img_to_glb.py`:

```python
import os
os.environ["SPCONV_ALGO"] = "native"

from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils

pipeline = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
pipeline.cuda()

image = Image.open("assets/example_image/T.png")
outputs = pipeline.run(image, seed=1)

glb = postprocessing_utils.to_glb(
    outputs["gaussian"][0],
    outputs["mesh"][0],
    simplify=0.95,
    texture_size=1024,
)
glb.export("output.glb")
print("Saved output.glb")
```

Run it:

```bash
python3 img_to_glb.py
```

## 4. Clean Up When Done

Copy your exported `.glb` assets back (`scp root@<instance-ip>:~/TRELLIS/output.glb ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
