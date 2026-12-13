# Running Ray Serve LLM on a Rented Cloud GPU

Deploy an OpenAI-compatible LLM service with **Ray Serve LLM** (`ray.serve.llm`) on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, multi-GPU / multi-replica routing, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU Configuration

Ray Serve LLM wraps vLLM engines behind a scalable HTTP router, making it easy to run either multiple single-GPU replicas or tensor-parallel deployments on a multi-GPU instance:

| Model Size | Precision | Suggested GPU Setup |
| :--- | :--- | :--- |
| 7B–8B | BF16 / FP16 | 1× 24 GB (or 2× 24 GB for 2 replicas) |
| 14B | BF16 / FP16 | 1× 48 GB (or 1× 24 GB with FP8/AWQ) |
| 32B | BF16 / FP16 | 1× 80 GB or 2× 48 GB (`tensor_parallel_size: 2`) |
| 70B | FP8 / AWQ | 1× 80 GB or 2× 48 GB (`tensor_parallel_size: 2`) |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Ray Serve LLM

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/ray-llm-env
source ~/ray-llm-env/bin/activate
pip install --upgrade pip
pip install "ray[serve,llm]" vllm
```

Verify CUDA visibility:

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
```

## 3. Define and Launch the Serve Application

Save the following as `serve_llm.py`:

```python
from ray import serve
from ray.serve.llm import LLMConfig, build_openai_app

llm_config = LLMConfig(
    model_loading_config={
        "model_id": "qwen2.5-7b-instruct",
        "model_source": "Qwen/Qwen2.5-7B-Instruct",
    },
    deployment_config={
        "autoscaling_config": {
            "min_replicas": 1,
            "max_replicas": 1,
        }
    },
    engine_kwargs={
        "tensor_parallel_size": 1,
        "max_model_len": 8192,
    },
)

app = build_openai_app({"llm_configs": [llm_config]})
```

Start Ray and deploy the OpenAI-compatible endpoint on port `8000`:

```bash
ray start --head
serve run serve_llm:app --host 0.0.0.0 --port 8000
```

> For multi-GPU tensor parallelism, set `"tensor_parallel_size": 2` (matching your GPU count). For multi-replica throughput on a 2-GPU instance with a single-GPU model, keep `"tensor_parallel_size": 1` and set `"min_replicas": 2, "max_replicas": 2`.

## 4. Query via the OpenAI Python SDK

From your local machine (through an SSH tunnel `ssh -L 8000:127.0.0.1:8000 root@<instance-ip>`) or directly on the instance:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Explain tensor parallelism vs data parallelism in 3 bullets."}],
    temperature=0.5,
)
print(resp.choices[0].message.content)
```

## 5. Clean Up When Done

Stop Ray (`ray stop`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) once your workload completes — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
