# MergeKit Model Merging (SLERP / TIES / DARE) on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

`mergekit` combines two or more compatible checkpoints (same architecture and tokenizer) using SLERP, TIES, DARE-TIES, or linear merging without running a full training loop. Running `mergekit-yaml` with `--cuda` on a rented GPU accelerates tensor math and lets you immediately evaluate the merged checkpoint with vLLM or `lm-eval`.

## 1. Memory Planning

| Model size | Merge method | Typical VRAM + RAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM (2–3 models) | SLERP / DARE-TIES (`--cuda --lazy-unpickle`) | 16–24 GB VRAM, 32 GB+ RAM | `--lazy-unpickle` loads one tensor at a time instead of holding all models in RAM |
| 14B LLM (2–3 models) | DARE-TIES (`--cuda --lazy-unpickle`) | 24–48 GB VRAM, 48 GB+ RAM | Add `--low-cpu-memory` if host RAM is tight |
| 32B–70B LLM | DARE-TIES (`--cuda --lazy-unpickle --low-cpu-memory`) | 48–80 GB VRAM, 96 GB+ RAM | Output is sharded into `.safetensors` files |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
git clone https://github.com/arcee-ai/mergekit.git
cd mergekit

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Verify CUDA visibility and the `mergekit-yaml` CLI:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
mergekit-yaml --help | head -n 5
```

## 3. DARE-TIES Merge Config (`dare_ties.yml`)

Create `dare_ties.yml` to merge two fine-tuned 7B models onto a shared base checkpoint:

```yaml
models:
  - model: Qwen/Qwen2.5-7B-Instruct
    # base model (no extra parameters needed)
  - model: ./checkpoints/qwen25-7b-domain-a
    parameters:
      density: 0.6
      weight: 0.5
  - model: ./checkpoints/qwen25-7b-domain-b
    parameters:
      density: 0.6
      weight: 0.5

merge_method: dare_ties
base_model: Qwen/Qwen2.5-7B-Instruct
parameters:
  int8_mask: true
dtype: bfloat16
```

> Tip: For a 2-model interpolation without a separate base model, use `merge_method: slerp` with `slices:` and a `t` schedule across `self_attn` and `mlp` layers.

## 4. Run the Merge on GPU

```bash
source .venv/bin/activate

mergekit-yaml dare_ties.yml ./outputs/qwen25-7b-merged \
  --cuda \
  --lazy-unpickle \
  --copy-tokenizer \
  --allow-crimes
```

Verify that `./outputs/qwen25-7b-merged/` contains `config.json`, `tokenizer.json`, and `model-*.safetensors`.

## 5. Smoke-Test the Merged Checkpoint

Before uploading or downloading the merged weights, run a quick generation check with `transformers` or vLLM:

```bash
python3 - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "./outputs/qwen25-7b-merged"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="auto")

inputs = tok.apply_chat_template(
    [{"role": "user", "content": "Explain DARE-TIES model merging in two sentences."}],
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

out = model.generate(inputs, max_new_tokens=96)
print(tok.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True))
PY
```

## 6. Common Pitfalls

- **Vocab size mismatch across models**: If one fine-tuned checkpoint added special tokens, pass `tokenizer_source: union` in the YAML or align vocab sizes before merging.
- **Host RAM spikes during large merges**: Always include `--lazy-unpickle` and `--low-cpu-memory` when merging 14B–70B models.
- **Over-pruning in DARE-TIES**: If the merged model outputs gibberish, raise `density` from `0.5`–`0.6` up to `0.7`–`0.8` or reduce per-model `weight`.

## 7. Clean Up

Once your merged checkpoint is uploaded or downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
