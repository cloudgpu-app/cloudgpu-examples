# Running OpenLLM (BentoML) on a Rented Cloud GPU

Serve open-weight LLMs with **OpenLLM** (`openllm serve`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, an OpenAI-compatible HTTP endpoint, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Model Size

OpenLLM runs vLLM under the hood and packages model configs into BentoML services:

| Model Size | Precision | Suggested GPU VRAM |
| :--- | :--- | :--- |
| 7B–8B | BF16 / FP16 | 16–24 GB |
| 14B | BF16 / FP16 | 32–48 GB (or 24 GB with AWQ/FP8) |
| 32B | AWQ / FP8 | 24–48 GB |
| 70B | AWQ / FP8 | 48 GB or 2× 24 GB / 1× 80 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install OpenLLM

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/openllm-env
source ~/openllm-env/bin/activate
pip install --upgrade pip
pip install openllm
```

Verify the CLI and GPU visibility:

```bash
openllm --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Start the OpenAI-Compatible Server

List available preconfigured models or serve directly on port `3000`:

```bash
openllm model list
openllm serve qwen2.5:7b --port 3000
```

For multi-GPU tensor parallelism, pass `--tp` (or configure the Bento service YAML) to match your GPU count.

## 4. Query via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -L 3000:127.0.0.1:3000 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:3000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": "Give me 3 concise tips for batching LLM inference requests."}],
    temperature=0.6,
)
print(resp.choices[0].message.content)
```

## 5. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your workload completes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
