#!/usr/bin/env python3
"""
Quick query examples for the CloudGPU Open-Weight LLM VRAM Requirements Dataset.

Maintained by the CloudGPU team (https://cloudgpu.app).
Interactive calculator: https://cloudgpu.app/gpu-vram-calculator

Usage:
    python3 query_examples.py
    python3 query_examples.py --gpu-vram 48 --context 8192
    python3 query_examples.py --model llama-3-3-70b
"""

import argparse
import csv
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
MAIN_PARQUET = DATA_DIR / "open_llm_vram_dataset.parquet"
MAIN_CSV = DATA_DIR / "open_llm_vram_dataset.csv"
CONC_PARQUET = DATA_DIR / "open_llm_vram_concurrency_fp8kv.parquet"
CONC_CSV = DATA_DIR / "open_llm_vram_concurrency_fp8kv.csv"
MAX_CTX_PARQUET = DATA_DIR / "open_llm_vram_max_context_by_gpu.parquet"
MAX_CTX_CSV = DATA_DIR / "open_llm_vram_max_context_by_gpu.csv"


def _has_duckdb() -> bool:
    try:
        import duckdb  # noqa: F401

        return True
    except ImportError:
        return False


def query_models_fitting_gpu(gpu_vram_gb: int = 48, context_length: int = 8192, limit: int = 10) -> None:
    """List the largest open-weight LLMs (by parameter count) that fit within a GPU VRAM budget."""
    print(f"\n=== Top {limit} Largest Models Fitting <= {gpu_vram_gb} GB VRAM (context={context_length}, concurrency=1) ===")
    if _has_duckdb() and MAIN_PARQUET.exists():
        import duckdb

        sql = f"""
        SELECT
            model_name,
            params_b,
            precision,
            ROUND(total_vram_gb, 2) AS total_vram_gb,
            ROUND({gpu_vram_gb} - total_vram_gb, 2) AS headroom_gb,
            vram_page_url
        FROM read_parquet('{MAIN_PARQUET.as_posix()}')
        WHERE context_length = {int(context_length)}
          AND total_vram_gb <= {float(gpu_vram_gb)}
        ORDER BY params_b DESC, total_vram_gb DESC
        LIMIT {int(limit)}
        """
        rows = duckdb.sql(sql).fetchall()
    else:
        rows = []
        with MAIN_CSV.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["context_length"]) == context_length and float(r["total_vram_gb"]) <= gpu_vram_gb:
                    total = float(r["total_vram_gb"])
                    rows.append((
                        r["model_name"],
                        float(r["params_b"]),
                        r["precision"],
                        round(total, 2),
                        round(gpu_vram_gb - total, 2),
                        r["vram_page_url"],
                    ))
        rows.sort(key=lambda x: (x[1], x[3]), reverse=True)
        rows = rows[:limit]

    print(f"{'Model':<36} {'Params(B)':>9} {'Precision':<24} {'VRAM(GB)':>9} {'Headroom':>9}")
    print("-" * 92)
    for model_name, params_b, precision, total_vram, headroom, _url in rows:
        print(f"{model_name:<36} {params_b:>9.1f} {precision:<24} {total_vram:>9.2f} {headroom:>8.2f}G")


def query_fp8_kv_savings(context_length: int = 131072, limit: int = 10) -> None:
    """Compare FP16 KV cache vs FP8 KV cache VRAM at concurrency=4 for long context."""
    print(f"\n=== Top {limit} FP8 KV Cache VRAM Savings (context={context_length}, concurrency=4, INT4 weights) ===")
    if _has_duckdb() and CONC_PARQUET.exists():
        import duckdb

        sql = f"""
        WITH fp16 AS (
            SELECT slug, model_name, kv_type, kv_cache_gb AS fp16_kv_gb, total_vram_gb AS fp16_total_gb
            FROM read_parquet('{CONC_PARQUET.as_posix()}')
            WHERE context_length = {int(context_length)}
              AND bits_per_param = 4.0
              AND kv_cache_precision = 'FP16'
        ),
        fp8 AS (
            SELECT slug, kv_cache_gb AS fp8_kv_gb, total_vram_gb AS fp8_total_gb
            FROM read_parquet('{CONC_PARQUET.as_posix()}')
            WHERE context_length = {int(context_length)}
              AND bits_per_param = 4.0
              AND kv_cache_precision = 'FP8'
        )
        SELECT
            f16.model_name,
            f16.kv_type,
            ROUND(f16.fp16_total_gb, 2) AS fp16_total_gb,
            ROUND(f8.fp8_total_gb, 2) AS fp8_total_gb,
            ROUND(f16.fp16_total_gb - f8.fp8_total_gb, 2) AS saved_gb
        FROM fp16 f16
        JOIN fp8 f8 ON f16.slug = f8.slug
        ORDER BY saved_gb DESC
        LIMIT {int(limit)}
        """
        rows = duckdb.sql(sql).fetchall()
    else:
        fp16_map = {}
        fp8_map = {}
        with CONC_CSV.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["context_length"]) != context_length or float(r["bits_per_param"]) != 4.0:
                    continue
                if r["kv_cache_precision"] == "FP16":
                    fp16_map[r["slug"]] = (r["model_name"], r["kv_type"], float(r["total_vram_gb"]))
                elif r["kv_cache_precision"] == "FP8":
                    fp8_map[r["slug"]] = float(r["total_vram_gb"])
        rows = []
        for slug, (name, kv_type, t16) in fp16_map.items():
            if slug in fp8_map:
                t8 = fp8_map[slug]
                rows.append((name, kv_type, round(t16, 2), round(t8, 2), round(t16 - t8, 2)))
        rows.sort(key=lambda x: x[4], reverse=True)
        rows = rows[:limit]

    print(f"{'Model':<36} {'KV':<5} {'FP16 KV Total':>14} {'FP8 KV Total':>14} {'Saved':>10}")
    print("-" * 84)
    for name, kv_type, t16, t8, saved in rows:
        print(f"{name:<36} {kv_type:<5} {t16:>13.2f}G {t8:>13.2f}G {saved:>9.2f}G")


def query_model_breakdown(slug: str) -> None:
    """Print full VRAM breakdown for a specific model slug across precisions and contexts."""
    print(f"\n=== VRAM Breakdown for '{slug}' (concurrency=1, FP16 KV) ===")
    rows = []
    with MAIN_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["slug"] == slug:
                rows.append(r)
    if not rows:
        print(f"No rows found for slug '{slug}'. Check model_architecture_index.csv for valid slugs.")
        return

    print(f"Model: {rows[0]['model_name']} | Params: {rows[0]['params_b']}B | KV: {rows[0]['kv_type']}")
    print(f"Page:  {rows[0]['vram_page_url']}")
    print(f"{'Precision':<26} {'Context':>8} {'Weights':>9} {'KV Cache':>9} {'Overhead':>9} {'Total':>9}  {'Entry GPU Fit'}")
    print("-" * 105)
    for r in rows:
        print(
            f"{r['precision']:<26} {int(r['context_length']):>8} "
            f"{float(r['weights_gb']):>8.2f}G {float(r['kv_cache_gb']):>8.2f}G "
            f"{float(r['overhead_gb']):>8.2f}G {float(r['total_vram_gb']):>8.2f}G  "
            f"{r['recommended_gpu']}"
        )


def query_max_context(slug: str) -> None:
    """Print single-GPU maximum context capacity (FP16 KV vs FP8 KV) for a model slug."""
    print(f"\n=== Single-GPU Max Context Capacity for '{slug}' (concurrency=1) ===")
    rows = []
    if MAX_CTX_CSV.exists():
        with MAX_CTX_CSV.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["slug"] == slug:
                    rows.append(r)
    if not rows:
        print(f"No max-context rows found for slug '{slug}'.")
        return

    print(f"Model: {rows[0]['model_name']} | Params: {rows[0]['params_b']}B | KV: {rows[0]['kv_type']}")
    print(f"{'Precision':<26} {'Base(GB)':>8} {'24G(FP16/FP8)':>17} {'48G(FP16/FP8)':>17} {'80G(FP16/FP8)':>17} {'141G(FP16/FP8)':>17}")
    print("-" * 108)
    for r in rows:
        def _fmt(v: str) -> str:
            n = int(float(v))
            return "-" if n <= 0 else (f"{n // 1024}K" if n >= 1024 else str(n))

        c24 = f"{_fmt(r['max_tokens_24gb_fp16kv'])}/{_fmt(r['max_tokens_24gb_fp8kv'])}"
        c48 = f"{_fmt(r['max_tokens_48gb_fp16kv'])}/{_fmt(r['max_tokens_48gb_fp8kv'])}"
        c80 = f"{_fmt(r['max_tokens_80gb_fp16kv'])}/{_fmt(r['max_tokens_80gb_fp8kv'])}"
        c141 = f"{_fmt(r['max_tokens_141gb_fp16kv'])}/{_fmt(r['max_tokens_141gb_fp8kv'])}"
        print(f"{r['precision']:<26} {float(r['base_vram_gb']):>7.2f}G {c24:>17} {c48:>17} {c80:>17} {c141:>17}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query CloudGPU Open-Weight LLM VRAM Requirements Dataset")
    parser.add_argument("--gpu-vram", type=int, default=48, help="GPU VRAM budget in GB (e.g., 24, 48, 80)")
    parser.add_argument("--context", type=int, default=8192, help="Context length in tokens (8192, 32768, 131072)")
    parser.add_argument("--model", type=str, default="llama-3-3-70b", help="Model slug to inspect")
    parser.add_argument("--limit", type=int, default=8, help="Number of rows to display")
    parser.add_argument("--max-context", action="store_true", help="Also print single-GPU max context capacity table")
    args = parser.parse_args()

    query_models_fitting_gpu(gpu_vram_gb=args.gpu_vram, context_length=args.context, limit=args.limit)
    query_fp8_kv_savings(context_length=131072, limit=args.limit)
    query_model_breakdown(slug=args.model)
    if args.max_context:
        query_max_context(slug=args.model)


if __name__ == "__main__":
    main()
