"""Gradio Space app for the CloudGPU LLM VRAM Calculator."""

from __future__ import annotations

import gradio as gr

from vram_calc import PRECISION_BITS, UTM, estimate_vram, load_models

MODELS = load_models()
MODEL_MAP = {m["name"]: m for m in MODELS}
MODEL_NAMES = list(MODEL_MAP.keys())


def run_calculator(
    model_name: str,
    precision_label: str,
    context_length: int,
    concurrency: int,
    fp8_kv: bool,
) -> tuple[str, str]:
    model = MODEL_MAP[model_name]
    bits = PRECISION_BITS[precision_label]
    est = estimate_vram(
        model=model,
        bits_per_param=bits,
        context_length=int(context_length),
        concurrency=int(concurrency),
        fp8_kv=bool(fp8_kv),
    )

    model_page = f"https://cloudgpu.app/vram/{est.slug}{UTM}"
    calc_page = f"https://cloudgpu.app/gpu-vram-calculator{UTM}"
    pricing_page = f"https://cloudgpu.app/pricing{UTM}"

    summary = (
        f"### {est.model_name}\n\n"
        f"| Component | Estimated VRAM |\n"
        f"|---|---:|\n"
        f"| Model weights (`params × bits ÷ 8`) | **{est.weights_gb:.2f} GB** |\n"
        f"| KV cache ({context_length:,} ctx × {concurrency} seq{' · FP8 KV' if fp8_kv else ''}) | **{est.kv_cache_gb:.2f} GB** |\n"
        f"| Runtime overhead (`1 GB + 5% weights`) | **{est.overhead_gb:.2f} GB** |\n"
        f"| **Total estimated VRAM** | **{est.total_gb:.2f} GB** |\n\n"
        f"- Dedicated model page: [{est.slug} on CloudGPU]({model_page})\n"
        f"- Full 100-model calculator (6 languages): [cloudgpu.app/gpu-vram-calculator]({calc_page})\n"
        f"- Per-minute billing & live rates: [cloudgpu.app/pricing]({pricing_page})\n"
    )

    if not est.fits:
        gpu_md = "No single-node configuration up to 8× B200 fits this workload. Lower context/concurrency or use 4-bit quantization."
    else:
        rows = [
            "| Recommended GPU | Total VRAM | Headroom | Rent Page |",
            "|---|---:|---:|---|",
        ]
        for item in est.fits:
            rows.append(
                f"| {item['gpu']} | {item['total_vram_gb']} GB | +{item['headroom_gb']:.2f} GB | [View GPU]({item['url']}) |"
            )
        gpu_md = "\n".join(rows)

    return summary, gpu_md


with gr.Blocks(title="CloudGPU LLM VRAM Calculator") as demo:
    gr.Markdown(
        "# CloudGPU LLM VRAM Calculator\n"
        "We're the **CloudGPU team**. Estimate GPU VRAM (weights + KV cache + runtime overhead) "
        "from official Hugging Face `config.json` specs, and see which GPUs fit.\n\n"
        f"[Full 100-Model Calculator](https://cloudgpu.app/gpu-vram-calculator{UTM}) · "
        f"[Pricing (per-minute billing)](https://cloudgpu.app/pricing{UTM}) · "
        f"[Live Availability](https://cloudgpu.app/deploy{UTM})"
    )

    with gr.Row():
        model_dd = gr.Dropdown(choices=MODEL_NAMES, value="Qwen3-32B", label="Model")
        prec_dd = gr.Dropdown(
            choices=list(PRECISION_BITS.keys()),
            value="INT4 / AWQ / GPTQ / Q4 (4-bit)",
            label="Weight Precision",
        )

    with gr.Row():
        ctx_slider = gr.Slider(minimum=2048, maximum=131072, step=2048, value=32768, label="Context Length (tokens)")
        conc_slider = gr.Slider(minimum=1, maximum=32, step=1, value=1, label="Concurrent Sequences")
        fp8_chk = gr.Checkbox(value=False, label="FP8 KV Cache (halves KV memory)")

    calc_btn = gr.Button("Estimate VRAM", variant="primary")
    out_summary = gr.Markdown()
    out_gpus = gr.Markdown()

    inputs = [model_dd, prec_dd, ctx_slider, conc_slider, fp8_chk]
    calc_btn.click(run_calculator, inputs=inputs, outputs=[out_summary, out_gpus])
    for comp in inputs:
        comp.change(run_calculator, inputs=inputs, outputs=[out_summary, out_gpus])

    demo.load(run_calculator, inputs=inputs, outputs=[out_summary, out_gpus])

if __name__ == "__main__":
    demo.launch()
