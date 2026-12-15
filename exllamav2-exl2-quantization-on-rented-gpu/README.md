# ExLlamaV2 EXL2 Quantization (Custom Bits-per-Weight) on a Rented GPU

> Disclosure: We're the CloudGPU team. This guide uses [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see [pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)) as the reference rented GPU environment, and the commands work on any single-GPU Linux instance with CUDA and PyTorch.

Unlike fixed 4-bit or 8-bit formats, ExLlamaV2's **EXL2** quantizer lets you target any fractional bits-per-weight (such as `4.25 bpw`, `5.0 bpw`, or `6.5 bpw`) so a fine-tuned model uses almost every gigabyte of your target GPU's VRAM while preserving higher precision on sensitive layers.

## 1. VRAM Planning

| Source model size | EXL2 conversion (`convert.py`) | Typical VRAM | Notes |
| --- | --- | --- | --- |
| 7B–9B LLM (BF16 source) | `4.5 bpw` / `6.0 bpw` | 16–24 GB | Single-pass measurement + quantization |
| 14B–32B LLM (BF16 source) | `4.25 bpw` / `5.0 bpw` | 24–48 GB | Save `measurement.json` (`-om`) once, then reuse it for multiple bitrates |
| 70B LLM (BF16 source) | `3.5 bpw` / `4.25 bpw` | 48–80 GB | Layer-by-layer quantization bounds peak VRAM |

Check current GPU options on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) or estimate memory budgets with the [GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Environment Setup

```bash
git clone https://github.com/turboderp/exllamav2.git
cd exllamav2

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install exllamav2 huggingface_hub
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Download the BF16 Source Checkpoint

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
  --local-dir ./models/qwen25-7b-bf16
```

## 4. Measure Once, Quantize to Any Bitrate

Running `convert.py` in `tmux` prevents an SSH disconnect from interrupting long 32B/70B runs:

```bash
tmux new -s exl2-quant
source .venv/bin/activate

# Step 1: Measure layer sensitivity once (outputs work/measurement.json)
python3 convert.py \
  -i ./models/qwen25-7b-bf16 \
  -o ./work/qwen25-7b \
  -om ./work/qwen25-7b/measurement.json

# Step 2: Quantize to 4.5 bpw using the saved measurement
python3 convert.py \
  -i ./models/qwen25-7b-bf16 \
  -o ./work/qwen25-7b \
  -cf ./exports/qwen25-7b-exl2-4.5bpw \
  -m ./work/qwen25-7b/measurement.json \
  -b 4.5 \
  -hb 6
```

> `-hb 6` keeps the `lm_head` at 6 bits for better output quality. To produce a second bitrate (for example `6.0 bpw`), re-run Step 2 with `-b 6.0` and a new `-cf` directory without repeating Step 1.

## 5. Smoke-Test the EXL2 Output

```bash
python3 test_inference.py \
  -m ./exports/qwen25-7b-exl2-4.5bpw \
  -p "Explain why EXL2 supports fractional bits-per-weight in two sentences." \
  -t 96
```

## 6. Common Pitfalls

- **Re-measuring for every bitrate**: Always pass `-om` on the first run and `-m` on subsequent runs so you only pay the calibration/measurement time once.
- **Wrong `hb` (head bits)**: Dropping `-hb` below `6` often hurts perplexity disproportionately relative to the small VRAM savings; keep `-hb 6` or `-hb 8`.
- **Missing tokenizer files in `-cf`**: `convert.py` copies `config.json` and tokenizer files into the `-cf` folder; verify `tokenizer.json` and `tokenizer_config.json` are present before uploading or serving with TabbyAPI.

## 7. Clean Up

Once your EXL2 folder is uploaded or downloaded and verified, destroy the rented GPU instance so billing stops immediately (per-minute billing, 1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).
