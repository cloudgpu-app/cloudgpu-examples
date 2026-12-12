# Running OpenRLHF (DPO / GRPO / PPO) on CloudGPU

We're the CloudGPU team. This guide shows how to run [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) post-training (SFT, DPO, and GRPO/PPO with vLLM rollouts) on a rented CloudGPU instance, estimate VRAM before launching, and serve the fine-tuned model.

- GPU VRAM calculator (inference, LoRA, QLoRA & full fine-tuning): [VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4)
- Fine-tuning GPU rental: [Rent GPU for LoRA Fine-Tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Live GPU inventory & pricing (per-minute billing, 1-minute minimum, stops when destroyed): [Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) · [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)

## Step 1: Estimate VRAM and Launch a GPU

Estimate base weights, LoRA/optimizer states, and sequence-length overhead with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) before picking a GPU.

Check live GPU availability at [https://cloudgpu.app/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4) and launch a PyTorch / CUDA instance. Billing is per minute, 1-minute minimum, and stops when the instance is destroyed (see [Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Step 2: Install OpenRLHF

SSH into your CloudGPU instance and install OpenRLHF:

```bash
pip install -U openrlhf
```

Verify GPU visibility and DeepSpeed:

```bash
nvidia-smi
python -c "import openrlhf, deepspeed; print('openrlhf ready')"
```

## Step 3: Run a LoRA DPO Training Job

Launch a single-node DPO run with DeepSpeed ZeRO-2 and LoRA:

```bash
deepspeed --module openrlhf.cli.train_dpo \
  --save_path ./checkpoint/qwen2.5-7b-dpo \
  --save_steps -1 \
  --logging_steps 1 \
  --eval_steps -1 \
  --train_batch_size 64 \
  --micro_train_batch_size 2 \
  --pretrain Qwen/Qwen2.5-7B-Instruct \
  --bf16 \
  --max_epochs 1 \
  --max_len 2048 \
  --zero_stage 2 \
  --learning_rate 5e-6 \
  --beta 0.1 \
  --dataset OpenRLHF/preference_dataset_mixture2_and_safe_pku \
  --apply_chat_template \
  --chosen_key chosen \
  --rejected_key rejected \
  --lora_rank 16 \
  --lora_alpha 32 \
  --gradient_checkpointing
```

For multi-GPU GRPO/PPO with vLLM rollouts, start a local Ray cluster (`ray start --head`) and run `openrlhf.cli.train_ppo_ray` with `--colocate_all_models` or dedicated vLLM rollout GPUs.

## Step 4: Serve the Post-Trained Checkpoint

After merging LoRA weights or saving a full Hugging Face checkpoint, deploy it with the [vLLM template](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4) on CloudGPU.

## Notes

- Upload checkpoints to Hugging Face or persistent storage before destroying the instance.
- Remember to destroy your rented GPU instance when finished so per-minute billing stops.
