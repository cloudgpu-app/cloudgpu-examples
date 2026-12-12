# Running verl (GRPO / PPO Post-Training) on CloudGPU

We're the CloudGPU team. This guide shows how to run [verl](https://github.com/volcengine/verl) RL post-training (GRPO / PPO with vLLM rollouts) on a rented CloudGPU instance, estimate VRAM before launching, and serve the resulting checkpoint.

- GPU VRAM calculator (inference, LoRA, QLoRA & full fine-tuning): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- Fine-tuning GPU rental: [Rent GPU for LoRA Fine-Tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Launch a GPU

RL post-training (such as GRPO with colocated vLLM rollouts) holds actor weights, optimizer states, gradients, and rollout KV cache simultaneously, so plan headroom carefully with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4).

Check live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install verl

SSH into your CloudGPU instance and install `verl` with vLLM rollout support:

```bash
git clone --depth 1 https://github.com/volcengine/verl.git
cd verl
pip install -e ".[vllm]"
```

Verify GPU visibility and Ray:

```bash
nvidia-smi
python -c "import verl, vllm, ray; print('verl ready')"
```

## Step 3: Run a Minimal GRPO Training Job

Prepare a parquet dataset (for example, GSM8K using `verl`'s built-in script) and launch GRPO with vLLM rollouts:

```bash
python3 examples/data_preprocess/gsm8k.py --local_dir ~/data/gsm8k

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files=~/data/gsm8k/train.parquet \
  data.val_files=~/data/gsm8k/test.parquet \
  data.train_batch_size=64 \
  data.max_prompt_length=512 \
  data.max_response_length=1024 \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.rollout.n=4 \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.total_epochs=1
```

Adjust `trainer.n_gpus_per_node`, `actor_rollout_ref.rollout.gpu_memory_utilization`, and batch sizes to fit your GPU memory budget.

## Step 4: Serve the Post-Trained Checkpoint

After training finishes, convert the checkpoint to Hugging Face format using `verl`'s model merger and deploy it with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) on CloudGPU.

## Notes

- Upload checkpoints to Hugging Face or persistent storage before destroying the instance.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
