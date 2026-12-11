"""Gradio Space app for the CloudGPU LLM VRAM Calculator (EN / 中文 / 日本語)."""

from __future__ import annotations

import gradio as gr

from vram_calc import (
    PRECISION_BITS,
    UTM,
    compare_precisions,
    estimate_lora_vram,
    estimate_vram,
    filter_models_by_vram,
    load_models,
    max_concurrency_for_vram,
    max_context_for_vram,
)

MODELS = load_models()
MODEL_MAP = {m["name"]: m for m in MODELS}
MODEL_NAMES = list(MODEL_MAP.keys())

LANG_CHOICES = ["English", "中文", "日本語"]

I18N = {
    "English": {
        "header": (
            "# CloudGPU LLM VRAM Calculator\n"
            "We're the **CloudGPU team**. Estimate GPU VRAM (weights + KV cache + runtime overhead) "
            "from official Hugging Face `config.json` specs, and see which GPUs fit.\n\n"
            f"[Full 100-Model Calculator](https://cloudgpu.app/gpu-vram-calculator{UTM}) · "
            f"[Pricing (per-minute billing)](https://cloudgpu.app/pricing{UTM}) · "
            f"[Live Availability](https://cloudgpu.app/deploy{UTM})"
        ),
        "calc_url": f"https://cloudgpu.app/gpu-vram-calculator{UTM}",
        "model_prefix": "https://cloudgpu.app/vram",
        "pricing_url": f"https://cloudgpu.app/pricing{UTM}",
        "comp": "Component",
        "est": "Estimated VRAM",
        "weights": "Model weights (`params × bits ÷ 8`)",
        "kv": "KV cache",
        "overhead": "Runtime overhead (`1 GB + 5% weights`)",
        "total": "**Total estimated VRAM**",
        "dedicated": "Dedicated model page",
        "full_calc": "Full 100-model calculator (6 languages)",
        "billing": "Per-minute billing (1-min minimum, stops when destroyed)",
        "no_fit": "No single-node configuration up to 8× B200 fits this workload. Lower context/concurrency or use 4-bit quantization.",
        "gpu_col": "Recommended GPU",
        "vram_col": "Total VRAM",
        "headroom_col": "Headroom",
        "rent_col": "Rent Page",
        "view_gpu": "View GPU",
        "note": "_Estimates based on official model config; real usage varies by inference engine and batch shape._",
        "fit_title": "### Models fitting within {vram:g} GB VRAM ({count} / {total})",
        "fit_none": "No catalog models fit within {vram:g} GB VRAM at this precision/context. Try 4-bit quantization, shorter context, or FP8 KV cache.",
        "model_col": "Model",
        "weights_col": "Weights",
        "kv_col": "KV Cache",
        "total_col": "Total",
        "page_col": "VRAM Page",
        "view_model": "Details",
        "compare_title": "#### Precision Comparison (FP16 / FP8 / INT4)",
        "prec_col": "Precision",
        "rec_gpu_col": "Smallest Fitting GPU",
        "none_fit_short": "Exceeds 8x B200",
        "maxctx_title": "### Max Context for {model} on {vram:g} GB VRAM",
        "maxctx_no_fit": "Weights + runtime overhead ({used:.2f} GB) already exceed {vram:g} GB VRAM. Try 4-bit quantization or a larger GPU.",
        "kv_budget": "Available KV cache budget",
        "max_ctx_fp16": "Max context (FP16/BF16 KV)",
        "max_ctx_fp8": "Max context (FP8 KV)",
        "tokens_unit": "tokens",
        "lora_title": "### {mode} Fine-Tuning VRAM for {model}",
        "lora_base": "Base model weights",
        "lora_adapter": "LoRA adapters + gradients",
        "lora_opt": "Optimizer states",
        "lora_act": "Activations",
        "lora_overhead": "Training overhead (`1.5 GB + 5% base`)",
        "lora_guide": "LoRA fine-tuning GPU guide",
        "lora_url": f"https://cloudgpu.app/rent-gpu-for-lora-fine-tuning{UTM}",
        "maxconc_title": "### Max Concurrency for {model} on {vram:g} GB VRAM ({ctx:,} tokens)",
        "maxconc_no_fit": "Weights + runtime overhead ({used:.2f} GB) already exceed {vram:g} GB VRAM. Try 4-bit quantization or a larger GPU.",
        "max_conc_fp16": "Max concurrent sequences (FP16/BF16 KV)",
        "max_conc_fp8": "Max concurrent sequences (FP8 KV)",
        "seqs_unit": "sequences",
        "vllm_guide": "vLLM / high-concurrency serving GPU guide",
        "vllm_url": f"https://cloudgpu.app/rent-gpu-for-vllm{UTM}",
    },
    "中文": {
        "header": (
            "# CloudGPU 大模型显存计算器\n"
            "我们是 **CloudGPU 团队**。基于 Hugging Face 官方 `config.json` 参数估算模型权重、KV Cache 与运行时开销，并列出可装下的 GPU 配置。\n\n"
            f"[完整 100 模型显存计算器](https://cloudgpu.app/zh/gpu-vram-calculator{UTM}) · "
            f"[价格（按分钟计费，销毁即停）](https://cloudgpu.app/zh/pricing{UTM}) · "
            f"[实时库存](https://cloudgpu.app/zh/deploy{UTM})"
        ),
        "calc_url": f"https://cloudgpu.app/zh/gpu-vram-calculator{UTM}",
        "model_prefix": "https://cloudgpu.app/zh/vram",
        "pricing_url": f"https://cloudgpu.app/zh/pricing{UTM}",
        "comp": "显存组成",
        "est": "估算显存",
        "weights": "模型权重 (`参数量 × 位数 ÷ 8`)",
        "kv": "KV Cache",
        "overhead": "运行时开销 (`1 GB + 权重 5%`)",
        "total": "**总计估算显存**",
        "dedicated": "该模型专属显存页",
        "full_calc": "完整 100 模型显存计算器（6 种语言）",
        "billing": "按分钟计费、1 分钟起、销毁即停止计费（价格见官网）",
        "no_fit": "单机最高 8× B200 仍无法装下当前配置，请降低上下文长度/并发或改用 4-bit 量化。",
        "gpu_col": "推荐显卡配置",
        "vram_col": "总显存",
        "headroom_col": "余量",
        "rent_col": "租卡页",
        "view_gpu": "查看显卡",
        "note": "_以上为基于官方模型配置的估算值，实际占用会随推理框架与批次形态波动，建议预留余量。_",
        "fit_title": "### {vram:g} GB 显存内可装下的模型（{count} / {total}）",
        "fit_none": "当前精度与上下文下没有模型能装进 {vram:g} GB 显存，请尝试 4-bit 量化、缩短上下文或开启 FP8 KV Cache。",
        "model_col": "模型",
        "weights_col": "权重",
        "kv_col": "KV Cache",
        "total_col": "总显存",
        "page_col": "模型显存页",
        "view_model": "查看详情",
        "compare_title": "#### 多精度显存对比（FP16 / FP8 / INT4）",
        "prec_col": "权重精度",
        "rec_gpu_col": "最小可装下显卡",
        "none_fit_short": "超出 8× B200",
        "maxctx_title": "### {model} 在 {vram:g} GB 显存下的最大上下文长度",
        "maxctx_no_fit": "模型权重与运行时开销（{used:.2f} GB）已超过 {vram:g} GB 显存，请尝试 4-bit 量化或更大显存的显卡。",
        "kv_budget": "可用于 KV Cache 的显存预算",
        "max_ctx_fp16": "最大上下文（FP16/BF16 KV）",
        "max_ctx_fp8": "最大上下文（FP8 KV）",
        "tokens_unit": "tokens",
        "lora_title": "### {model} {mode} 微调显存估算",
        "lora_base": "基座模型权重",
        "lora_adapter": "LoRA 适配器权重与梯度",
        "lora_opt": "优化器状态",
        "lora_act": "激活值（Activations）",
        "lora_overhead": "训练运行时开销 (`1.5 GB + 基座 5%`)",
        "lora_guide": "LoRA 微调租卡指南",
        "lora_url": f"https://cloudgpu.app/zh/rent-gpu-for-lora-fine-tuning{UTM}",
        "maxconc_title": "### {model} 在 {vram:g} GB 显存下的最大并发数（{ctx:,} tokens）",
        "maxconc_no_fit": "模型权重与运行时开销（{used:.2f} GB）已超过 {vram:g} GB 显存，请尝试 4-bit 量化或更大显存的显卡。",
        "max_conc_fp16": "最大并发序列数（FP16/BF16 KV）",
        "max_conc_fp8": "最大并发序列数（FP8 KV）",
        "seqs_unit": "路并发",
        "vllm_guide": "vLLM 高并发推理租卡指南",
        "vllm_url": f"https://cloudgpu.app/zh/rent-gpu-for-vllm{UTM}",
    },
    "日本語": {
        "header": (
            "# CloudGPU LLM VRAM 計算機\n"
            "**CloudGPU チーム**が提供する MIT ライセンスの計算ツールです。Hugging Face 公式 `config.json` に基づき、重み・KV キャッシュ・実行オーバーヘッドの合計 VRAM と推奨 GPU を試算します。\n\n"
            f"[100 モデル対応 Web 版計算機](https://cloudgpu.app/ja/gpu-vram-calculator{UTM}) · "
            f"[料金（分単位課金・削除で課金停止）](https://cloudgpu.app/ja/pricing{UTM}) · "
            f"[リアルタイム在庫](https://cloudgpu.app/ja/deploy{UTM})"
        ),
        "calc_url": f"https://cloudgpu.app/ja/gpu-vram-calculator{UTM}",
        "model_prefix": "https://cloudgpu.app/ja/vram",
        "pricing_url": f"https://cloudgpu.app/ja/pricing{UTM}",
        "comp": "内訳",
        "est": "推定 VRAM",
        "weights": "モデル重み (`パラメータ数 × ビット数 ÷ 8`)",
        "kv": "KV キャッシュ",
        "overhead": "実行オーバーヘッド (`1 GB + 重みの 5%`)",
        "total": "**合計推定 VRAM**",
        "dedicated": "モデル別 VRAM ページ",
        "full_calc": "100 モデル対応計算機（6 言語）",
        "billing": "分単位課金・最低 1 分・インスタンス削除で課金停止",
        "no_fit": "単一ノード最大 8× B200 でも収まりません。コンテキスト長や同時実行数を下げるか 4-bit 量子化をお試しください。",
        "gpu_col": "推奨 GPU 構成",
        "vram_col": "合計 VRAM",
        "headroom_col": "余裕",
        "rent_col": "詳細",
        "view_gpu": "GPU を見る",
        "note": "_公式モデル設定に基づく推定値です。実際の使用量は推論エンジンやバッチ構成により変動します。_",
        "fit_title": "### {vram:g} GB VRAM に収まるモデル（{count} / {total}）",
        "fit_none": "この精度・コンテキスト長では {vram:g} GB VRAM に収まるモデルがありません。4-bit 量子化・コンテキスト短縮・FP8 KV キャッシュをお試しください。",
        "model_col": "モデル",
        "weights_col": "重み",
        "kv_col": "KV キャッシュ",
        "total_col": "合計",
        "page_col": "詳細ページ",
        "view_model": "詳細",
        "compare_title": "#### 量子化精度別の VRAM 比較（FP16 / FP8 / INT4）",
        "prec_col": "精度",
        "rec_gpu_col": "最小推奨 GPU",
        "none_fit_short": "8× B200 超過",
        "maxctx_title": "### {vram:g} GB VRAM での {model} 最大コンテキスト長",
        "maxctx_no_fit": "重みと実行オーバーヘッド（{used:.2f} GB）が {vram:g} GB VRAM を超えています。4-bit 量子化または大容量 GPU をお試しください。",
        "kv_budget": "KV キャッシュに使える VRAM 枠",
        "max_ctx_fp16": "最大コンテキスト長（FP16/BF16 KV）",
        "max_ctx_fp8": "最大コンテキスト長（FP8 KV）",
        "tokens_unit": "tokens",
        "lora_title": "### {model} の {mode} ファインチューニング VRAM 推定",
        "lora_base": "ベースモデル重み",
        "lora_adapter": "LoRA アダプタ + 勾配",
        "lora_opt": "オプティマイザ状態",
        "lora_act": "アクティベーション",
        "lora_overhead": "学習オーバーヘッド (`1.5 GB + ベース 5%`)",
        "lora_guide": "LoRA 学習向け GPU ガイド",
        "lora_url": f"https://cloudgpu.app/ja/rent-gpu-for-lora-fine-tuning{UTM}",
        "maxconc_title": "### {vram:g} GB VRAM での {model} 最大同時実行数（{ctx:,} tokens）",
        "maxconc_no_fit": "重みと実行オーバーヘッド（{used:.2f} GB）が {vram:g} GB VRAM を超えています。4-bit 量子化または大容量 GPU をお試しください。",
        "max_conc_fp16": "最大同時シーケンス数（FP16/BF16 KV）",
        "max_conc_fp8": "最大同時シーケンス数（FP8 KV）",
        "seqs_unit": "並列",
        "vllm_guide": "vLLM 高並列推論向け GPU ガイド",
        "vllm_url": f"https://cloudgpu.app/ja/rent-gpu-for-vllm{UTM}",
    },
}


try:
    import spaces
    _gpu_decorator = spaces.GPU(duration=10)
except Exception:
    def _gpu_decorator(fn):
        return fn


@_gpu_decorator
def run_calculator(
    lang: str,
    model_name: str,
    precision_label: str,
    context_length: int,
    concurrency: int,
    fp8_kv: bool,
) -> tuple[str, str, str]:
    t = I18N.get(lang, I18N["English"])
    model = MODEL_MAP[model_name]
    bits = PRECISION_BITS[precision_label]
    est = estimate_vram(
        model=model,
        bits_per_param=bits,
        context_length=int(context_length),
        concurrency=int(concurrency),
        fp8_kv=bool(fp8_kv),
    )

    model_page = f"{t['model_prefix']}/{est.slug}{UTM}"

    summary = (
        f"### {est.model_name}\n\n"
        f"| {t['comp']} | {t['est']} |\n"
        f"|---|---:|\n"
        f"| {t['weights']} | **{est.weights_gb:.2f} GB** |\n"
        f"| {t['kv']} ({context_length:,} ctx × {concurrency} seq{' · FP8 KV' if fp8_kv else ''}) | **{est.kv_cache_gb:.2f} GB** |\n"
        f"| {t['overhead']} | **{est.overhead_gb:.2f} GB** |\n"
        f"| {t['total']} | **{est.total_gb:.2f} GB** |\n\n"
        f"- {t['dedicated']}: [{est.slug}]({model_page})\n"
        f"- {t['full_calc']}: [cloudgpu.app/gpu-vram-calculator]({t['calc_url']})\n"
        f"- {t['billing']}: [cloudgpu.app/pricing]({t['pricing_url']})\n\n"
        f"{t['note']}\n"
    )

    if not est.fits:
        gpu_md = t["no_fit"]
    else:
        rows = [
            f"| {t['gpu_col']} | {t['vram_col']} | {t['headroom_col']} | {t['rent_col']} |",
            "|---|---:|---:|---|",
        ]
        for item in est.fits:
            rows.append(
                f"| {item['gpu']} | {item['total_vram_gb']} GB | +{item['headroom_gb']:.2f} GB | [{t['view_gpu']}]({item['url']}) |"
            )
        gpu_md = "\n".join(rows)

    cmp_rows = compare_precisions(
        model=model,
        context_length=int(context_length),
        concurrency=int(concurrency),
        fp8_kv=bool(fp8_kv),
    )
    cmp_lines = [
        "",
        t["compare_title"],
        "",
        f"| {t['prec_col']} | {t['weights_col']} | {t['kv_col']} | {t['total_col']} | {t['rec_gpu_col']} |",
        "|---|---:|---:|---:|---|",
    ]
    for r in cmp_rows:
        rec_gpu = r["recommended_gpu"] or t["none_fit_short"]
        cmp_lines.append(
            f"| {r['precision']} | {r['weights_gb']:.2f} GB | {r['kv_cache_gb']:.2f} GB | **{r['total_gb']:.2f} GB** | {rec_gpu} |"
        )
    gpu_md = gpu_md + "\n" + "\n".join(cmp_lines)

    return t["header"], summary, gpu_md


def run_fit_filter(
    lang: str,
    max_vram_gb: float,
    precision_label: str,
    context_length: int,
    concurrency: int,
    fp8_kv: bool,
) -> tuple[str, str]:
    t = I18N.get(lang, I18N["English"])
    bits = PRECISION_BITS[precision_label]
    fitting = filter_models_by_vram(
        models=MODELS,
        max_vram_gb=float(max_vram_gb),
        bits_per_param=bits,
        context_length=int(context_length),
        concurrency=int(concurrency),
        fp8_kv=bool(fp8_kv),
    )
    if not fitting:
        return t["header"], t["fit_none"].format(vram=float(max_vram_gb))

    lines = [
        t["fit_title"].format(vram=float(max_vram_gb), count=len(fitting), total=len(MODELS)),
        "",
        f"| {t['model_col']} | {t['weights_col']} | {t['kv_col']} | {t['total_col']} | {t['headroom_col']} | {t['page_col']} |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for est in fitting:
        headroom = float(max_vram_gb) - est.total_gb
        url = f"{t['model_prefix']}/{est.slug}{UTM}"
        lines.append(
            f"| {est.model_name} | {est.weights_gb:.2f} GB | {est.kv_cache_gb:.2f} GB | "
            f"**{est.total_gb:.2f} GB** | +{headroom:.2f} GB | [{t['view_model']}]({url}) |"
        )
    lines.append("")
    lines.append(t["note"])
    return t["header"], "\n".join(lines)


def run_max_context(
    lang: str,
    model_name: str,
    max_vram_gb: float,
    precision_label: str,
    concurrency: int,
) -> tuple[str, str]:
    t = I18N.get(lang, I18N["English"])
    model = MODEL_MAP[model_name]
    bits = PRECISION_BITS[precision_label]
    info_fp16 = max_context_for_vram(
        model=model,
        max_vram_gb=float(max_vram_gb),
        bits_per_param=bits,
        concurrency=int(concurrency),
        fp8_kv=False,
    )
    info_fp8 = max_context_for_vram(
        model=model,
        max_vram_gb=float(max_vram_gb),
        bits_per_param=bits,
        concurrency=int(concurrency),
        fp8_kv=True,
    )
    model_page = f"{t['model_prefix']}/{info_fp16['slug']}{UTM}"
    title = t["maxctx_title"].format(model=info_fp16["model"], vram=float(max_vram_gb))
    used = info_fp16["weights_gb"] + info_fp16["overhead_gb"]

    if info_fp16["kv_budget_gb"] <= 0:
        md = (
            f"{title}\n\n"
            f"{t['maxctx_no_fit'].format(used=used, vram=float(max_vram_gb))}\n\n"
            f"- {t['dedicated']}: [{info_fp16['slug']}]({model_page})\n"
            f"- {t['full_calc']}: [cloudgpu.app/gpu-vram-calculator]({t['calc_url']})\n"
            f"- {t['billing']}: [cloudgpu.app/pricing]({t['pricing_url']})\n"
        )
        return t["header"], md

    md = (
        f"{title}\n\n"
        f"| {t['comp']} | {t['est']} |\n"
        f"|---|---:|\n"
        f"| {t['weights']} | **{info_fp16['weights_gb']:.2f} GB** |\n"
        f"| {t['overhead']} | **{info_fp16['overhead_gb']:.2f} GB** |\n"
        f"| {t['kv_budget']} | **{info_fp16['kv_budget_gb']:.2f} GB** |\n"
        f"| {t['max_ctx_fp16']} (×{int(concurrency)}) | **{info_fp16['max_context_tokens']:,} {t['tokens_unit']}** |\n"
        f"| {t['max_ctx_fp8']} (×{int(concurrency)}) | **{info_fp8['max_context_tokens']:,} {t['tokens_unit']}** |\n\n"
        f"- {t['dedicated']}: [{info_fp16['slug']}]({model_page})\n"
        f"- {t['full_calc']}: [cloudgpu.app/gpu-vram-calculator]({t['calc_url']})\n"
        f"- {t['billing']}: [cloudgpu.app/pricing]({t['pricing_url']})\n\n"
        f"{t['note']}\n"
    )
    return t["header"], md


def run_max_concurrency(
    lang: str,
    model_name: str,
    max_vram_gb: float,
    precision_label: str,
    context_length: int,
) -> tuple[str, str]:
    t = I18N.get(lang, I18N["English"])
    model = MODEL_MAP[model_name]
    bits = PRECISION_BITS[precision_label]
    info_fp16 = max_concurrency_for_vram(
        model=model,
        max_vram_gb=float(max_vram_gb),
        bits_per_param=bits,
        context_length=int(context_length),
        fp8_kv=False,
    )
    info_fp8 = max_concurrency_for_vram(
        model=model,
        max_vram_gb=float(max_vram_gb),
        bits_per_param=bits,
        context_length=int(context_length),
        fp8_kv=True,
    )
    model_page = f"{t['model_prefix']}/{info_fp16['slug']}{UTM}"
    title = t["maxconc_title"].format(
        model=info_fp16["model"],
        vram=float(max_vram_gb),
        ctx=int(context_length),
    )
    used = info_fp16["weights_gb"] + info_fp16["overhead_gb"]

    if info_fp16["kv_budget_gb"] <= 0:
        md = (
            f"{title}\n\n"
            f"{t['maxconc_no_fit'].format(used=used, vram=float(max_vram_gb))}\n\n"
            f"- {t['dedicated']}: [{info_fp16['slug']}]({model_page})\n"
            f"- {t['vllm_guide']}: [cloudgpu.app/rent-gpu-for-vllm]({t['vllm_url']})\n"
            f"- {t['full_calc']}: [cloudgpu.app/gpu-vram-calculator]({t['calc_url']})\n"
            f"- {t['billing']}: [cloudgpu.app/pricing]({t['pricing_url']})\n"
        )
        return t["header"], md

    md = (
        f"{title}\n\n"
        f"| {t['comp']} | {t['est']} |\n"
        f"|---|---:|\n"
        f"| {t['weights']} | **{info_fp16['weights_gb']:.2f} GB** |\n"
        f"| {t['overhead']} | **{info_fp16['overhead_gb']:.2f} GB** |\n"
        f"| {t['kv_budget']} | **{info_fp16['kv_budget_gb']:.2f} GB** |\n"
        f"| {t['max_conc_fp16']} | **{info_fp16['max_concurrency']:,} {t['seqs_unit']}** |\n"
        f"| {t['max_conc_fp8']} | **{info_fp8['max_concurrency']:,} {t['seqs_unit']}** |\n\n"
        f"- {t['dedicated']}: [{info_fp16['slug']}]({model_page})\n"
        f"- {t['vllm_guide']}: [cloudgpu.app/rent-gpu-for-vllm]({t['vllm_url']})\n"
        f"- {t['full_calc']}: [cloudgpu.app/gpu-vram-calculator]({t['calc_url']})\n"
        f"- {t['billing']}: [cloudgpu.app/pricing]({t['pricing_url']})\n\n"
        f"{t['note']}\n"
    )
    return t["header"], md


def run_lora_estimator(
    lang: str,
    model_name: str,
    precision_label: str,
    seq_length: int,
    batch_size: int,
    lora_rank: int,
    optimizer_label: str,
    grad_ckpt: bool,
) -> tuple[str, str, str]:
    t = I18N.get(lang, I18N["English"])
    model = MODEL_MAP[model_name]
    bits = PRECISION_BITS[precision_label]
    opt_bits = 8 if "8-bit" in optimizer_label else 32
    est = estimate_lora_vram(
        model=model,
        bits_per_param=bits,
        seq_length=int(seq_length),
        batch_size=int(batch_size),
        lora_rank=int(lora_rank),
        optimizer_bits=opt_bits,
        grad_checkpointing=bool(grad_ckpt),
    )
    model_page = f"{t['model_prefix']}/{est['slug']}{UTM}"
    summary = (
        f"{t['lora_title'].format(mode=est['mode'], model=est['model'])}\n\n"
        f"| {t['comp']} | {t['est']} |\n"
        f"|---|---:|\n"
        f"| {t['lora_base']} ({bits:g}-bit) | **{est['base_weights_gb']:.2f} GB** |\n"
        f"| {t['lora_adapter']} (r={int(lora_rank)}) | **{est['lora_adapter_and_grads_gb']:.2f} GB** |\n"
        f"| {t['lora_opt']} ({opt_bits}-bit AdamW) | **{est['optimizer_gb']:.2f} GB** |\n"
        f"| {t['lora_act']} (seq {int(seq_length):,} × bs {int(batch_size)}{' · grad ckpt' if grad_ckpt else ''}) | **{est['activations_gb']:.2f} GB** |\n"
        f"| {t['lora_overhead']} | **{est['overhead_gb']:.2f} GB** |\n"
        f"| {t['total']} | **{est['total_gb']:.2f} GB** |\n\n"
        f"- {t['lora_guide']}: [cloudgpu.app/rent-gpu-for-lora-fine-tuning]({t['lora_url']})\n"
        f"- {t['dedicated']}: [{est['slug']}]({model_page})\n"
        f"- {t['billing']}: [cloudgpu.app/pricing]({t['pricing_url']})\n\n"
        f"{t['note']}\n"
    )
    if not est["fits"]:
        gpu_md = t["no_fit"]
    else:
        rows = [
            f"| {t['gpu_col']} | {t['vram_col']} | {t['headroom_col']} | {t['rent_col']} |",
            "|---|---:|---:|---|",
        ]
        for item in est["fits"]:
            rows.append(
                f"| {item['gpu']} | {item['total_vram_gb']} GB | +{item['headroom_gb']:.2f} GB | [{t['view_gpu']}]({item['url']}) |"
            )
        gpu_md = "\n".join(rows)
    return t["header"], summary, gpu_md


with gr.Blocks(title="CloudGPU LLM VRAM Calculator") as demo:
    header_md = gr.Markdown(I18N["English"]["header"])

    with gr.Row():
        lang_radio = gr.Radio(
            choices=LANG_CHOICES,
            value="English",
            label="Language / 语言 / 言語",
        )

    with gr.Tabs():
        with gr.Tab("Model Calculator / 单模型估算 / モデル試算"):
            with gr.Row():
                model_dd = gr.Dropdown(choices=MODEL_NAMES, value="Qwen3-32B", label="Model / 模型 / モデル")
                prec_dd = gr.Dropdown(
                    choices=list(PRECISION_BITS.keys()),
                    value="INT4 / AWQ / GPTQ / Q4 (4-bit)",
                    label="Weight Precision / 权重精度 / 重み精度",
                )

            with gr.Row():
                ctx_slider = gr.Slider(
                    minimum=2048,
                    maximum=131072,
                    step=2048,
                    value=32768,
                    label="Context Length (tokens) / 上下文长度 / コンテキスト長",
                )
                conc_slider = gr.Slider(
                    minimum=1,
                    maximum=32,
                    step=1,
                    value=1,
                    label="Concurrent Sequences / 并发数 / 同時実行数",
                )
                fp8_chk = gr.Checkbox(value=False, label="FP8 KV Cache (halves KV memory)")

            calc_btn = gr.Button("Estimate VRAM / 计算显存 / VRAM を試算", variant="primary")
            out_summary = gr.Markdown()
            out_gpus = gr.Markdown()

            inputs = [lang_radio, model_dd, prec_dd, ctx_slider, conc_slider, fp8_chk]
            outputs = [header_md, out_summary, out_gpus]
            calc_btn.click(run_calculator, inputs=inputs, outputs=outputs)
            for comp in inputs:
                comp.change(run_calculator, inputs=inputs, outputs=outputs)

            demo.load(run_calculator, inputs=inputs, outputs=outputs)

        with gr.Tab("What Fits My GPU? / 显存反向筛选 / GPU 容量から探す"):
            with gr.Row():
                vram_slider = gr.Slider(
                    minimum=8,
                    maximum=640,
                    step=8,
                    value=24,
                    label="Available VRAM (GB) / 可用显存 / 利用可能 VRAM",
                )
                fit_prec_dd = gr.Dropdown(
                    choices=list(PRECISION_BITS.keys()),
                    value="INT4 / AWQ / GPTQ / Q4 (4-bit)",
                    label="Weight Precision / 权重精度 / 重み精度",
                )

            with gr.Row():
                fit_ctx_slider = gr.Slider(
                    minimum=2048,
                    maximum=131072,
                    step=2048,
                    value=8192,
                    label="Context Length (tokens) / 上下文长度 / コンテキスト長",
                )
                fit_conc_slider = gr.Slider(
                    minimum=1,
                    maximum=32,
                    step=1,
                    value=1,
                    label="Concurrent Sequences / 并发数 / 同時実行数",
                )
                fit_fp8_chk = gr.Checkbox(value=False, label="FP8 KV Cache (halves KV memory)")

            fit_btn = gr.Button("Find Fitting Models / 筛选可运行模型 / 動作モデルを検索", variant="primary")
            out_fit = gr.Markdown()

            fit_inputs = [lang_radio, vram_slider, fit_prec_dd, fit_ctx_slider, fit_conc_slider, fit_fp8_chk]
            fit_outputs = [header_md, out_fit]
            fit_btn.click(run_fit_filter, inputs=fit_inputs, outputs=fit_outputs)
            for comp in fit_inputs:
                comp.change(run_fit_filter, inputs=fit_inputs, outputs=fit_outputs)

            demo.load(run_fit_filter, inputs=fit_inputs, outputs=fit_outputs)

        with gr.Tab("Max Context for My GPU / 显存反算最大上下文 / 最大コンテキスト逆算"):
            with gr.Row():
                mc_model_dd = gr.Dropdown(choices=MODEL_NAMES, value="Qwen3-32B", label="Model / 模型 / モデル")
                mc_prec_dd = gr.Dropdown(
                    choices=list(PRECISION_BITS.keys()),
                    value="INT4 / AWQ / GPTQ / Q4 (4-bit)",
                    label="Weight Precision / 权重精度 / 重み精度",
                )

            with gr.Row():
                mc_vram_slider = gr.Slider(
                    minimum=8,
                    maximum=640,
                    step=8,
                    value=24,
                    label="Available VRAM (GB) / 可用显存 / 利用可能 VRAM",
                )
                mc_conc_slider = gr.Slider(
                    minimum=1,
                    maximum=32,
                    step=1,
                    value=1,
                    label="Concurrent Sequences / 并发数 / 同時実行数",
                )

            mc_btn = gr.Button("Calculate Max Context / 反算最大上下文 / 最大コンテキストを算出", variant="primary")
            out_mc = gr.Markdown()

            mc_inputs = [lang_radio, mc_model_dd, mc_vram_slider, mc_prec_dd, mc_conc_slider]
            mc_outputs = [header_md, out_mc]
            mc_btn.click(run_max_context, inputs=mc_inputs, outputs=mc_outputs)
            for comp in mc_inputs:
                comp.change(run_max_context, inputs=mc_inputs, outputs=mc_outputs)

            demo.load(run_max_context, inputs=mc_inputs, outputs=mc_outputs)

        with gr.Tab("Max Concurrency for My GPU / 显存反算最大并发 / 最大同時実行数の逆算"):
            with gr.Row():
                mconc_model_dd = gr.Dropdown(choices=MODEL_NAMES, value="Qwen3-32B", label="Model / 模型 / モデル")
                mconc_prec_dd = gr.Dropdown(
                    choices=list(PRECISION_BITS.keys()),
                    value="INT4 / AWQ / GPTQ / Q4 (4-bit)",
                    label="Weight Precision / 权重精度 / 重み精度",
                )

            with gr.Row():
                mconc_vram_slider = gr.Slider(
                    minimum=8,
                    maximum=640,
                    step=8,
                    value=80,
                    label="Available VRAM (GB) / 可用显存 / 利用可能 VRAM",
                )
                mconc_ctx_slider = gr.Slider(
                    minimum=2048,
                    maximum=131072,
                    step=2048,
                    value=8192,
                    label="Context Length (tokens) / 上下文长度 / コンテキスト長",
                )

            mconc_btn = gr.Button("Calculate Max Concurrency / 反算最大并发 / 最大同時実行数を算出", variant="primary")
            out_mconc = gr.Markdown()

            mconc_inputs = [lang_radio, mconc_model_dd, mconc_vram_slider, mconc_prec_dd, mconc_ctx_slider]
            mconc_outputs = [header_md, out_mconc]
            mconc_btn.click(run_max_concurrency, inputs=mconc_inputs, outputs=mconc_outputs)
            for comp in mconc_inputs:
                comp.change(run_max_concurrency, inputs=mconc_inputs, outputs=mconc_outputs)

            demo.load(run_max_concurrency, inputs=mconc_inputs, outputs=mconc_outputs)

        with gr.Tab("QLoRA / LoRA Fine-Tuning / LoRA 微调显存 / LoRA 学習"):
            with gr.Row():
                lora_model_dd = gr.Dropdown(choices=MODEL_NAMES, value="Qwen3-32B", label="Model / 模型 / モデル")
                lora_prec_dd = gr.Dropdown(
                    choices=list(PRECISION_BITS.keys()),
                    value="INT4 / AWQ / GPTQ / Q4 (4-bit)",
                    label="Base Precision (4-bit = QLoRA, 16-bit = LoRA) / 基座精度 / ベース精度",
                )

            with gr.Row():
                lora_seq_slider = gr.Slider(
                    minimum=512,
                    maximum=32768,
                    step=512,
                    value=2048,
                    label="Sequence Length (tokens) / 序列长度 / シーケンス長",
                )
                lora_bs_slider = gr.Slider(
                    minimum=1,
                    maximum=16,
                    step=1,
                    value=1,
                    label="Micro-Batch Size / 微批次大小 / マイクロバッチ",
                )
                lora_rank_slider = gr.Slider(
                    minimum=4,
                    maximum=128,
                    step=4,
                    value=16,
                    label="LoRA Rank (r)",
                )

            with gr.Row():
                lora_opt_dd = gr.Dropdown(
                    choices=["8-bit Paged AdamW", "32-bit AdamW"],
                    value="8-bit Paged AdamW",
                    label="Optimizer / 优化器 / オプティマイザ",
                )
                lora_ckpt_chk = gr.Checkbox(value=True, label="Gradient Checkpointing / 梯度检查点 / 勾配チェックポイント")

            lora_btn = gr.Button("Estimate Fine-Tuning VRAM / 估算微调显存 / 学習 VRAM を試算", variant="primary")
            out_lora_summary = gr.Markdown()
            out_lora_gpus = gr.Markdown()

            lora_inputs = [
                lang_radio,
                lora_model_dd,
                lora_prec_dd,
                lora_seq_slider,
                lora_bs_slider,
                lora_rank_slider,
                lora_opt_dd,
                lora_ckpt_chk,
            ]
            lora_outputs = [header_md, out_lora_summary, out_lora_gpus]
            lora_btn.click(run_lora_estimator, inputs=lora_inputs, outputs=lora_outputs)
            for comp in lora_inputs:
                comp.change(run_lora_estimator, inputs=lora_inputs, outputs=lora_outputs)

            demo.load(run_lora_estimator, inputs=lora_inputs, outputs=lora_outputs)

if __name__ == "__main__":
    demo.launch()
