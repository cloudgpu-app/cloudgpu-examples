# Running LLaMA-Factory Fine-Tuning on CloudGPU

We're the CloudGPU team. This guide shows how to run [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) LoRA and QLoRA fine-tuning on a rented CloudGPU instance, estimate VRAM before launching, and serve the resulting adapter.

- GPU VRAM calculator (inference, LoRA, QLoRA & full fine-tuning): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- LoRA fine-tuning GPU rental: [Rent GPU for LoRA Fine-Tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Pick a GPU

Before renting a GPU, check how much VRAM your base model, quantization (4-bit QLoRA vs. 16-bit LoRA), sequence length, and batch size require using the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

Check live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install LLaMA-Factory

SSH into your CloudGPU instance and install LLaMA-Factory:

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics,bitsandbytes]"
```

Verify GPU visibility:

```bash
nvidia-smi
llamafactory-cli env
```

## Step 3: Run a QLoRA SFT Job

Create a training config `qwen3_qlora_sft.yaml`:

```yaml
### model
model_name_or_path: Qwen/Qwen3-8B
quantization_bit: 4
quantization_method: bnb

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_target: all

### dataset
dataset: identity,alpaca_en_demo
template: qwen3
cutoff_len: 2048
overwrite_cache: true

### output
output_dir: saves/qwen3-8b/lora/sft
logging_steps: 10
save_steps: 200
overwrite_output_dir: true

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
bf16: true
gradient_checkpointing: true
```

Start training:

```bash
llamafactory-cli train qwen3_qlora_sft.yaml
```

Or launch the WebUI if you prefer interactive configuration:

```bash
GRADIO_SERVER_NAME=0.0.0.0 llamafactory-cli webui
```

## Step 4: Export or Serve the Fine-Tuned Model

Merge the LoRA adapter or serve it directly through an OpenAI-compatible endpoint:

```bash
llamafactory-cli api \
  --model_name_or_path Qwen/Qwen3-8B \
  --adapter_name_or_path saves/qwen3-8b/lora/sft \
  --template qwen3
```

For high-throughput serving after merging, you can also deploy the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) on CloudGPU.

## Notes

- Save checkpoints or merged weights to persistent storage or upload them to Hugging Face before destroying the instance.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
