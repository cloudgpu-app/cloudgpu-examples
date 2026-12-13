# Running NVIDIA Triton Inference Server on a Rented CloudGPU

We're the CloudGPU team. This guide shows how to deploy [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server) (with the vLLM or TensorRT-LLM backend) on a rented GPU and serve models with predictable per-minute billing.

- GPU VRAM calculator (size weights + KV cache before renting): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- Rent GPUs (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4)
- Pricing: [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## 1. Size Your GPU First

Check your target model, quantization, and context length in the [CloudGPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4), then rent a matching NVIDIA GPU on [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4).

## 2. Create a Minimal vLLM Model Repository for Triton

```bash
mkdir -p model_repository/llm/1
cat << 'EOF' > model_repository/llm/config.pbtxt
backend: "vllm"
instance_group [
  {
    count: 1
    kind: KIND_MODEL
  }
]
EOF

cat << 'EOF' > model_repository/llm/1/model.json
{
  "model": "Qwen/Qwen3-8B",
  "gpu_memory_utilization": 0.9,
  "max_model_len": 16384
}
EOF
```

## 3. Launch Triton Inference Server

```bash
docker run --gpus all --rm --net=host \
  -v "$(pwd)/model_repository:/models" \
  nvcr.io/nvidia/tritonserver:25.01-vllm-python-py3 \
  tritonserver --model-repository=/models --http-port=8000 --grpc-port=8001
```

## 4. Verify Health & Generate

```bash
curl -s http://127.0.0.1:8000/v2/health/ready
curl -s -X POST http://127.0.0.1:8000/v2/models/llm/generate \
  -H "Content-Type: application/json" \
  -d '{"text_input": "Explain KV cache paging in two sentences.", "parameters": {"max_tokens": 128}}'
```

## Notes

- Instance local disks are erased when you destroy the instance; persist model repositories or weights to external storage if needed.
- Destroy the instance from the CloudGPU dashboard when finished so per-minute billing stops.
