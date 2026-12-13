# Running MLC LLM on a Rented Cloud GPU

Serve quantized LLMs with **MLC LLM** (`mlc_llm serve`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, an OpenAI-compatible HTTP endpoint, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU by Quantization & Context

MLC LLM compiles models into TVM CUDA kernels with group-quantized weights (`q4f16_1`, `q4f32_1`, `q0f16`). Typical VRAM sizing:

| Model Size | MLC Quant | Approx. Weights | Suggested GPU VRAM |
| :--- | :--- | :--- | :--- |
| 8B | `q4f16_1` | ~4.5 GB | 16 GB+ |
| 14B | `q4f16_1` | ~8.0 GB | 16–24 GB |
| 32B | `q4f16_1` | ~18 GB | 24–48 GB |
| 70B | `q4f16_1` | ~38 GB | 48 GB or 2× 24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install MLC LLM (CUDA)

SSH into your CloudGPU instance and install the nightly CUDA wheels:

```bash
python3 -m venv ~/mlc-env
source ~/mlc-env/bin/activate
pip install --upgrade pip
pip install --pre -U -f https://mlc.ai/wheels mlc-llm-nightly-cu122 mlc-ai-nightly-cu122
```

Verify the installation and CUDA device:

```bash
python3 -c "import mlc_llm; print(mlc_llm.__file__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Start the OpenAI-Compatible Server

Launch `mlc_llm serve` with a prebuilt MLC Hugging Face checkpoint (MLC will download weights and compile the CUDA kernel library on first run):

```bash
mlc_llm serve HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC \
  --host 0.0.0.0 \
  --port 8000 \
  --mode server
```

For multi-GPU tensor parallelism (for example, 2 GPUs):

```bash
mlc_llm serve HF://mlc-ai/Llama-3.1-70B-Instruct-q4f16_1-MLC \
  --host 0.0.0.0 \
  --port 8000 \
  --overrides "tensor_parallel_shards=2"
```

## 4. Query via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -L 8000:127.0.0.1:8000 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="HF://mlc-ai/Llama-3.1-8B-Instruct-q4f16_1-MLC",
    messages=[{"role": "user", "content": "Give me 3 concise tips for CUDA kernel profiling."}],
    temperature=0.6,
)
print(resp.choices[0].message.content)
```

## 5. Clean Up When Done

Destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your workload completes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
