# Diffusers Wan 2.2 Image-to-Video with LoRA on a Rented Cloud GPU

Generate image-to-video clips with Wan 2.2 and a custom LoRA adapter using Hugging Face `diffusers` on a single rented GPU, with model CPU offload and VAE tiling to keep peak VRAM predictable.

*We're the CloudGPU team. This guide works on any Linux GPU host with CUDA and Python 3.10+.*

---

## 1. Size Your GPU Before Renting

Video diffusion transformers allocate large 3D latent tensors across frame count, height, and width:

- **24 GB VRAM:** Use `enable_model_cpu_offload()` and `vae.enable_tiling()` for 480p–720p clips (e.g., 49–81 frames).
- **48 GB–80 GB VRAM:** Keep the full pipeline on GPU for higher frame counts and faster iteration.

On [CloudGPU](https://cloudgpu.app), instances use per-minute billing (1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing) for current rates and availability).

---

## 2. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch diffusers transformers accelerate peft ftfy imageio imageio-ffmpeg pillow
```

---

## 3. Run Wan 2.2 I2V with a LoRA Adapter

Create `wan_i2v_lora.py`:

```python
import torch
from diffusers import WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"  # replace with your target Wan 2.2 checkpoint
LORA_PATH = "./my_wan_lora.safetensors"      # local path or repo ID

pipe = WanImageToVideoPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
)
pipe.load_lora_weights(LORA_PATH, adapter_name="custom")
pipe.set_adapters(["custom"], adapter_weights=[0.8])

# Reduce peak VRAM on 24 GB GPUs
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

image = load_image("input_frame.png").resize((832, 480))
generator = torch.Generator(device="cuda").manual_seed(42)

frames = pipe(
    image=image,
    prompt="slow cinematic camera push-in, soft natural lighting, crisp detail",
    negative_prompt="blurry, distorted, low quality, flickering",
    height=480,
    width=832,
    num_frames=49,
    num_inference_steps=30,
    guidance_scale=5.0,
    generator=generator,
).frames[0]

export_to_video(frames, "output_wan_lora.mp4", fps=16)
print("Saved output_wan_lora.mp4")
```

Run it:

```bash
python3 wan_i2v_lora.py
```

---

## 4. Practical Tips

- **Keep frame count valid:** Wan pipelines expect `num_frames = 4k + 1` (such as `33`, `49`, `65`, or `81`).
- **Avoid OOM during VAE decode:** Always keep `pipe.vae.enable_tiling()` enabled on 24 GB GPUs when rendering 720p or 81-frame clips.
- **Clean teardown:** Download `output_wan_lora.mp4` and destroy the GPU instance when finished so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [cloudgpu.app/pricing](https://cloudgpu.app/pricing)).
