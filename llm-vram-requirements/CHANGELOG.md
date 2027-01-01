# Changelog

All notable changes to the **CloudGPU Open-Weight LLM VRAM Requirements Dataset** are documented in this file.

## [2.71.0] - 2027-01-02

- Verified nine Hermes 3 70B scenarios at up to 131,072 positions. 297 rows fit, 72 exceed configured limits and 531 await review.

## [2.70.0] - 2027-01-02

- Verified Hermes 3 Llama 3.1 8B at three lengths and three precisions against 131,072 positions. 288 rows fit, 72 exceed configured limits and 540 remain unchecked.

## [2.69.0] - 2027-01-02

- Checked nine Devstral Small 2505 rows against 131,072 positions. 279 rows fit, 72 exceed configured limits and 549 await review.

## [2.68.0] - 2027-01-02

- Checked GLM-4-32B-0414 against 32,768 positions. Six scenarios fit and three exceed the configured limit. Across 900 rows, 270 fit, 72 exceed limits and 558 await review.

## [2.67.0] - 2027-01-01

- Verified all nine Mistral NeMo 12B rows against 131,072 positions. 264 rows fit configured limits, 69 exceed them and 567 await review.

## [2.66.0] - 2027-01-01

- Checked nine GPT-OSS-20B scenarios against 131,072 positions. 255 rows fit configured windows, 69 exceed them and 576 await review. Added a cache retention example for 16 GiB cards.

## [2.65.0] - 2027-01-01

- Verified nine GPT-OSS-120B rows against 131,072 positions. 246 rows fit configured windows, 69 exceed them and 585 await review. Documented the full-cache assumption for sliding layers.

## [2.64.0] - 2027-01-01

- Checked nine R1 Distill Llama 8B scenarios against 131,072 positions. 237 fit, 69 exceed limits and 594 await review.

## [2.63.0] - 2027-01-01

- Checked nine R1 Distill Qwen 7B scenarios against 131,072 positions. 228 fit, 69 exceed limits and 603 await verification.

## [2.62.0] - 2027-01-01

- Checked nine R1 Distill Qwen 14B scenarios against 131,072 positions. 219 fit, 69 exceed limits and 612 await review.

## [2.61.0] - 2027-01-01

- Verified GLM-4.5 at 131,072 positions across nine scenarios. 210 rows fit configured limits, 69 exceed them and 621 await review.

## [2.60.0] - 2027-01-01

- Checked Phi-4 and GLM-4.5-Air against their 16,384 and 131,072 position limits. Across 900 scenarios, 201 fit configured windows, 69 exceed them and 630 await verification.

## [2.59.0] - 2027-01-01

- Verified 18 R1 Distill scenarios at up to 131,072 positions. Of 900 scenarios, 189 fit configured limits, 63 exceed them and 648 await review.

## [2.58.0] - 2027-01-01

- Checked all nine Mistral Small 3.1 24B scenarios against the 131,072-position text configuration. 171 rows fit, 63 exceed configured limits and 666 await review.

## [2.57.0] - 2027-01-01

- Checked 18 R1 and V3.1 scenarios against 163,840 configured positions. The grid now has 162 within limits, 63 above and 675 unchecked. Memory values are unchanged.

## [2.56.0] - 2027-01-01

- Verified 262,144 positions for Qwen3-Coder-30B-A3B-Instruct and Qwen3-Coder-480B-A35B-Instruct. All 18 newly checked scenarios fit the configured window. Of 900 scenarios, 144 fit checked windows, 63 exceed them and 693 await verification.
- Recorded the configuration read date per model and added a 128K memory calculation for one coding sequence.

## [2.55.0] - 2026-12-31

- Verified 128,000 positions for Qwen2.5-VL-7B, 32B and 72B Instruct. Of 27 newly checked rows, 18 fit and nine exceed the configured window. Across 900 rows, 126 fit verified limits, 63 exceed them and 711 await review.

## [2.54.0] - 2026-12-31

- Checked the default 32,768-token window for Qwen2.5-72B-Instruct and Qwen2.5-Coder Instruct 7B, 14B and 32B. Of 36 newly checked scenarios, 24 fit and 12 exceed the window. Across 900 scenarios, 108 fit verified windows, 54 exceed them and 738 await review.

## [2.53.0] - 2026-12-31

- Checked 27 Qwen2.5 Instruct estimates for 3B, 7B and 32B. Eighteen fit the configured 32,768-token window and nine exceed it. The dataset now covers 84 scenarios within verified limits, 42 above them and 774 awaiting review.

## [2.52.0] - 2026-12-31

- Verified 27 Qwen2.5 Instruct scenarios across 0.5B, 1.5B and 14B. Each configuration allows 32,768 tokens by default. Eighteen scenarios fit and nine exceed that window. Across all 900 rows, 66 fit their checked limits, 33 exceed them and 801 await review.

## [2.51.0] - 2026-12-31

- Checked 27 scenarios for Qwen3-32B, Qwen3-30B-A3B and Qwen3-235B-A22B against their 40,960-token configurations. Eighteen fit the configured window and nine exceed it. The full table now has 72 checked scenarios and 828 awaiting verification.

## [2.50.0] - 2026-12-31

- Checked Qwen3-8B and Qwen3-14B against their 40,960-token configurations. Of 18 newly checked rows, 12 fit the context limit and six exceed it. Memory estimates are unchanged.

## [2.49.0] - 2026-12-31

- Verified the 40,960-token configuration limit for Qwen3-1.7B and Qwen3-4B. Added source URLs and check dates to 18 rows. Six 128K scenarios exceed the configured limit.

## [2.48.0] - 2026-12-31

- Flagged all three Qwen3-0.6B 128K estimates as exceeding the configured context window. Added context_status, config_url and config_checked_at to the main CSV and JSONL. Existing memory estimates are preserved.

## [2.47.0] - 2026-12-26

### Added
- Generated 18-row derived VRAM headroom margin summary table [`open_llm_vram_headroom_margin_summary.csv`](./open_llm_vram_headroom_margin_summary.csv) & `.jsonl` classifying fitting 24GB/48GB/80GB single-GPU deployments into tight (`<4 GB`), moderate (`4-12 GB`), and comfortable (`>12 GB`) headroom bands across 8K/32K/128K × INT4/FP8.
- Added English direct-answer guide [`LLM-HEADROOM-MARGIN-SUMMARY-GUIDE.md`](./LLM-HEADROOM-MARGIN-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.47.0` (`2026-12-26`).

## [2.46.0] - 2026-12-24

### Added
- Generated 6-row derived FP8 KV cache GPU tier downgrade summary table [`open_llm_vram_fp8kv_downgrade_summary.csv`](./open_llm_vram_fp8kv_downgrade_summary.csv) & `.jsonl` measuring median VRAM saved (GB/%) and newly unlocked 24 GB / 48 GB / 80 GB / 141 GB single-GPU model counts for FP16 KV → FP8 KV at concurrency=4 (32K & 128K).
- Added English direct-answer guide [`LLM-FP8KV-DOWNGRADE-SUMMARY-GUIDE.md`](./LLM-FP8KV-DOWNGRADE-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.46.0` (`2026-12-24`).

## [2.45.5] - 2026-12-24

### Added
- Added Hindi Quantization GPU Tier Downgrade Summary Guide [`LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.hi.md`](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.45.5` (`2026-12-24`).

## [2.45.4] - 2026-12-24

### Added
- Added Arabic Quantization GPU Tier Downgrade Summary Guide [`LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.ar.md`](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.45.4` (`2026-12-24`).

## [2.45.3] - 2026-12-24

### Added
- Added Indonesian Quantization GPU Tier Downgrade Summary Guide [`LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.id.md`](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.45.3` (`2026-12-24`).

## [2.45.2] - 2026-12-24

### Added
- Added Japanese Quantization GPU Tier Downgrade Summary Guide [`LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.ja.md`](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.45.2` (`2026-12-24`).

## [2.45.1] - 2026-12-24

### Added
- Added Simplified Chinese Quantization GPU Tier Downgrade Summary Guide [`LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.zh.md`](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.45.1` (`2026-12-24`).

## [2.45.0] - 2026-12-24

### Added
- Generated 9-row derived quantization GPU tier downgrade summary table [`open_llm_vram_quantization_downgrade_summary.csv`](./open_llm_vram_quantization_downgrade_summary.csv) & `.jsonl` measuring median VRAM saved (GB/%) and newly unlocked 24 GB / 48 GB / 80 GB single-GPU model counts for FP16→FP8, FP8→INT4, and FP16→INT4 at 8K/32K/128K.
- Added English direct-answer guide [`LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.md`](./LLM-QUANTIZATION-DOWNGRADE-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.45.0` (`2026-12-24`).

## [2.44.5] - 2026-12-24

### Added
- Added Hindi VRAM Component Breakdown Summary Guide [`LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.hi.md`](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.44.5` (`2026-12-24`).

## [2.44.4] - 2026-12-24

### Added
- Added Arabic VRAM Component Breakdown Summary Guide [`LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ar.md`](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.44.4` (`2026-12-24`).

## [2.44.3] - 2026-12-24

### Added
- Added Indonesian VRAM Component Breakdown Summary Guide [`LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.id.md`](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.44.3` (`2026-12-24`).

## [2.44.2] - 2026-12-24

### Added
- Added Japanese VRAM Component Breakdown Summary Guide [`LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ja.md`](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.44.2` (`2026-12-24`).

## [2.44.1] - 2026-12-24

### Added
- Added Simplified Chinese VRAM Component Breakdown Summary Guide [`LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.zh.md`](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.44.1` (`2026-12-24`).

## [2.44.0] - 2026-12-24

### Added
- Generated 9-row derived VRAM component breakdown summary table [`open_llm_vram_component_breakdown_summary.csv`](./open_llm_vram_component_breakdown_summary.csv) & `.jsonl` quantifying median weights, KV cache, and runtime overhead GB and % shares across 8K/32K/128K × FP16/FP8/INT4.
- Added English direct-answer guide [`LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md`](./LLM-VRAM-COMPONENT-BREAKDOWN-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.44.0` (`2026-12-24`).

## [2.43.5] - 2026-12-24

### Added
- Added Hindi Concurrency=4 Single-GPU VRAM Tier Coverage Summary Guide [`LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md`](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.43.5` (`2026-12-24`).

## [2.43.4] - 2026-12-24

### Added
- Added Arabic Concurrency=4 Single-GPU VRAM Tier Coverage Summary Guide [`LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md`](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.43.4` (`2026-12-24`).

## [2.43.3] - 2026-12-24

### Added
- Added Indonesian Concurrency=4 Single-GPU VRAM Tier Coverage Summary Guide [`LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md`](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.43.3` (`2026-12-24`).

## [2.43.2] - 2026-12-24

### Added
- Added Japanese Concurrency=4 Single-GPU VRAM Tier Coverage Summary Guide [`LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md`](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.43.2` (`2026-12-24`).

## [2.43.1] - 2026-12-24

### Added
- Added Simplified Chinese Concurrency=4 Single-GPU VRAM Tier Coverage Summary Guide [`LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md`](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.43.1` (`2026-12-24`).

## [2.43.0] - 2026-12-24

### Added
- Generated 12-row derived concurrency=4 single-GPU VRAM tier coverage summary table [`open_llm_vram_c4_gpu_tier_coverage_summary.csv`](./open_llm_vram_c4_gpu_tier_coverage_summary.csv) & `.jsonl` comparing FP16 KV vs FP8 KV across 6 GPU tiers (24–192 GB) at 32K/128K context.
- Added English direct-answer guide [`LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md`](./LLM-C4-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.43.0` (`2026-12-24`).

## [2.42.11] - 2026-12-24

### Added
- Added Hindi 128K Long-Context VRAM Summary Guide [`LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.hi.md`](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.42.11` (`2026-12-24`).

## [2.42.10] - 2026-12-24

### Added
- Added Arabic 128K Long-Context VRAM Summary Guide [`LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.ar.md`](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.42.10` (`2026-12-24`).

## [2.42.9] - 2026-12-24

### Added
- Added Indonesian 128K Long-Context VRAM Summary Guide [`LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.id.md`](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.42.9` (`2026-12-24`).

## [2.42.8] - 2026-12-24

### Added
- Added Japanese 128K Long-Context VRAM Summary Guide [`LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.ja.md`](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.42.8` (`2026-12-24`).

## [2.42.7] - 2026-12-24

### Added
- Added Simplified Chinese 128K Long-Context VRAM Summary Guide [`LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.zh.md`](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.42.7` (`2026-12-24`).

## [2.42.6] - 2026-12-24

### Added
- Added Hindi Single-GPU VRAM Tier Coverage Summary Guide [`LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md`](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.42.6` (`2026-12-24`).

## [2.42.5] - 2026-12-24

### Added
- Added Arabic Single-GPU VRAM Tier Coverage Summary Guide [`LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md`](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.42.5` (`2026-12-24`).

## [2.42.4] - 2026-12-24

### Added
- Added Indonesian Single-GPU VRAM Tier Coverage Summary Guide [`LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md`](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.42.4` (`2026-12-24`).

## [2.42.3] - 2026-12-24

### Added
- Added Japanese Single-GPU VRAM Tier Coverage Summary Guide [`LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md`](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.42.3` (`2026-12-24`).

## [2.42.2] - 2026-12-24

### Added
- Added Simplified Chinese Single-GPU VRAM Tier Coverage Summary Guide [`LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md`](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.42.2` (`2026-12-24`).

## [2.42.1] - 2026-12-24

### Added
- Added Hindi Context-Length VRAM Growth Summary Guide [`LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.hi.md`](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.42.1` (`2026-12-24`).

## [2.42.0] - 2026-12-24

### Added
- Generated 9-row derived single-GPU VRAM tier coverage summary table [`open_llm_vram_gpu_tier_coverage_summary.csv`](./open_llm_vram_gpu_tier_coverage_summary.csv) & `.jsonl` (6 VRAM tiers: 24 GB / 32 GB / 48 GB / 80 GB / 141 GB / 192 GB × 8K/32K/128K × FP16/FP8/INT4 model fit counts, percentages, and max parameter counts).
- Added English direct-answer guide [`LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md`](./LLM-GPU-TIER-COVERAGE-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.42.0` (`2026-12-24`).

## [2.41.9] - 2026-12-23

### Added
- Added Arabic Context-Length VRAM Growth Summary Guide [`LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ar.md`](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.41.9` (`2026-12-23`).

## [2.41.8] - 2026-12-23

### Added
- Added Indonesian Context-Length VRAM Growth Summary Guide [`LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.id.md`](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.41.8` (`2026-12-23`).

## [2.41.7] - 2026-12-23

### Added
- Added Japanese Context-Length VRAM Growth Summary Guide [`LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ja.md`](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.41.7` (`2026-12-23`).

## [2.41.6] - 2026-12-23

### Added
- Added Simplified Chinese Context-Length VRAM Growth Summary Guide [`LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.zh.md`](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.41.6` (`2026-12-23`).

## [2.41.5] - 2026-12-23

### Added
- Added Hindi Concurrency Overhead Summary Guide [`LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.hi.md`](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.41.5` (`2026-12-23`).

## [2.41.4] - 2026-12-23

### Added
- Added Arabic Concurrency Overhead Summary Guide [`LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.ar.md`](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.41.4` (`2026-12-23`).

## [2.41.3] - 2026-12-23

### Added
- Added Indonesian Concurrency Overhead Summary Guide [`LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.id.md`](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.41.3` (`2026-12-23`).

## [2.41.2] - 2026-12-23

### Added
- Added Japanese Concurrency Overhead Summary Guide [`LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.ja.md`](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.41.2` (`2026-12-23`).

## [2.41.1] - 2026-12-23

### Added
- Added Simplified Chinese Concurrency Overhead Summary Guide [`LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.zh.md`](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.41.1` (`2026-12-23`).

## [2.41.0] - 2026-12-23

### Added
- Generated 20-row derived concurrency overhead summary table [`open_llm_vram_concurrency_overhead_summary.csv`](./open_llm_vram_concurrency_overhead_summary.csv) & `.jsonl` measuring 1→4 concurrency VRAM jumps across all 100 models and 4 parameter tiers at 32K/128K context (FP16 vs FP8 KV cache).
- Added English direct-answer guide [`LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md`](./LLM-CONCURRENCY-OVERHEAD-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.41.0` (`2026-12-23`).

## [2.40.0] - 2026-12-23

### Added
- Generated 15-row derived context-length VRAM growth summary table [`open_llm_vram_context_growth_summary.csv`](./open_llm_vram_context_growth_summary.csv) & `.jsonl` (All 100 Models + 4 parameter tiers × FP16/FP8/INT4 comparing 8K → 32K → 128K median VRAM, delta GB, % growth, and 24GB/48GB/80GB single-GPU fit drop-off).
- Added English direct-answer guide [`LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md`](./LLM-CONTEXT-GROWTH-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.40.0` (`2026-12-23`).

## [2.39.0] - 2026-12-21

### Added
- Generated 15-row derived 128K long-context VRAM summary table [`open_llm_vram_128k_long_context_summary.csv`](./open_llm_vram_128k_long_context_summary.csv) & `.jsonl` (All 100 Models + 4 parameter tiers × FP16/FP8/INT4 at 128K context: min/median/max VRAM, median KV cache GB & share %, and 24GB/48GB/80GB/141GB/192GB single-GPU fit counts).
- Added English direct-answer guide [`LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md`](./LLM-128K-LONG-CONTEXT-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.39.0` (`2026-12-21`).

## [2.38.5] - 2026-12-21

### Added
- Added Hindi Model-Family VRAM Summary Guide [`LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.hi.md`](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.38.5` (`2026-12-21`).

## [2.38.4] - 2026-12-21

### Added
- Added Arabic Model-Family VRAM Summary Guide [`LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.ar.md`](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.38.4` (`2026-12-21`).

## [2.38.3] - 2026-12-21

### Added
- Added Indonesian Model-Family VRAM Summary Guide [`LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.id.md`](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.38.3` (`2026-12-21`).

## [2.38.2] - 2026-12-21

### Added
- Added Japanese Model-Family VRAM Summary Guide [`LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.ja.md`](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.38.2` (`2026-12-21`).

## [2.38.1] - 2026-12-21

### Added
- Added Simplified Chinese Model-Family VRAM Summary Guide [`LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.zh.md`](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.38.1` (`2026-12-21`).

## [2.38.0] - 2026-12-21

### Added
- Generated 30-row derived model-family VRAM summary table [`open_llm_vram_model_family_summary.csv`](./open_llm_vram_model_family_summary.csv) & `.jsonl` (10 families × FP16/FP8/INT4 at 32K context: min/median/max VRAM and 24GB/48GB/80GB single-GPU fit counts).
- Added English direct-answer guide [`LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.md`](./LLM-MODEL-FAMILY-VRAM-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.38.0` (`2026-12-21`).

## [2.37.5] - 2026-12-21

### Added
- Added Hindi Multi-GPU Cluster VRAM Coverage Summary Guide [`LLM-MULTI-GPU-SUMMARY-GUIDE.hi.md`](./LLM-MULTI-GPU-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.37.5` (`2026-12-21`).

## [2.37.4] - 2026-12-21

### Added
- Added Arabic Multi-GPU Cluster VRAM Coverage Summary Guide [`LLM-MULTI-GPU-SUMMARY-GUIDE.ar.md`](./LLM-MULTI-GPU-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.37.4` (`2026-12-21`).

## [2.37.3] - 2026-12-21

### Added
- Added Indonesian Multi-GPU Cluster VRAM Coverage Summary Guide [`LLM-MULTI-GPU-SUMMARY-GUIDE.id.md`](./LLM-MULTI-GPU-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.37.3` (`2026-12-21`).

## [2.37.2] - 2026-12-21

### Added
- Added Japanese Multi-GPU Cluster VRAM Coverage Summary Guide [`LLM-MULTI-GPU-SUMMARY-GUIDE.ja.md`](./LLM-MULTI-GPU-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.37.2` (`2026-12-21`).

## [2.37.1] - 2026-12-21

### Added
- Added Simplified Chinese Multi-GPU Cluster VRAM Coverage Summary Guide [`LLM-MULTI-GPU-SUMMARY-GUIDE.zh.md`](./LLM-MULTI-GPU-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.37.1` (`2026-12-21`).

## [2.37.0] - 2026-12-21

### Added
- Generated 54-row derived multi-GPU cluster summary table [`open_llm_vram_multi_gpu_summary.csv`](./open_llm_vram_multi_gpu_summary.csv) & `.jsonl` (6 GPU types × 2×/4×/8× × FP16/FP8/INT4 at 32K context: model coverage, newly unlocked models vs 1× GPU, and median headroom).
- Added English direct-answer guide [`LLM-MULTI-GPU-SUMMARY-GUIDE.md`](./LLM-MULTI-GPU-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.37.0` (`2026-12-21`).

## [2.36.5] - 2026-12-21

### Added
- Added Hindi Dense vs MoE & GQA vs MLA Architecture VRAM Summary Guide [`LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.hi.md`](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.36.5` (`2026-12-21`).

## [2.36.4] - 2026-12-21

### Added
- Added Arabic Dense vs MoE & GQA vs MLA Architecture VRAM Summary Guide [`LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ar.md`](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.36.4` (`2026-12-21`).

## [2.36.3] - 2026-12-21

### Added
- Added Indonesian Dense vs MoE & GQA vs MLA Architecture VRAM Summary Guide [`LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.id.md`](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.36.3` (`2026-12-21`).

## [2.36.2] - 2026-12-21

### Added
- Added Japanese Dense vs MoE & GQA vs MLA Architecture VRAM Summary Guide [`LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ja.md`](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.36.2` (`2026-12-21`).

## [2.36.1] - 2026-12-21

### Added
- Added Simplified Chinese Dense vs MoE & GQA vs MLA Architecture VRAM Summary Guide [`LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.zh.md`](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.36.1` (`2026-12-21`).

## [2.36.0] - 2026-12-21

### Added
- Generated 45-row derived architecture summary table [`open_llm_vram_architecture_summary.csv`](./open_llm_vram_architecture_summary.csv) & `.jsonl` comparing Dense (80 models, GQA) vs MoE (20 models: 13 GQA + 7 MLA) across 8K/32K/128K context and FP16/FP8/INT4 precisions.
- Added English direct-answer guide [`LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.md`](./LLM-ARCHITECTURE-VRAM-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.36.0` (`2026-12-21`).

## [2.35.9] - 2026-12-21

### Added
- Added Hindi Single-GPU Max Context Summary Guide [`LLM-MAX-CONTEXT-SUMMARY-GUIDE.hi.md`](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.35.9` (`2026-12-21`).

## [2.35.8] - 2026-12-21

### Added
- Added Arabic Single-GPU Max Context Summary Guide [`LLM-MAX-CONTEXT-SUMMARY-GUIDE.ar.md`](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.35.8` (`2026-12-21`).

## [2.35.7] - 2026-12-21

### Added
- Added Indonesian Single-GPU Max Context Summary Guide [`LLM-MAX-CONTEXT-SUMMARY-GUIDE.id.md`](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.35.7` (`2026-12-21`).

## [2.35.6] - 2026-12-21

### Added
- Added Japanese Single-GPU Max Context Summary Guide [`LLM-MAX-CONTEXT-SUMMARY-GUIDE.ja.md`](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.35.6` (`2026-12-21`).

## [2.35.5] - 2026-12-21

### Added
- Added Hindi Quantization VRAM Savings Summary Guide [`LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.hi.md`](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage), and bumped `CITATION.cff` to `2.35.5` (`2026-12-21`).

## [2.35.4] - 2026-12-21

### Added
- Added Arabic Quantization VRAM Savings Summary Guide [`LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ar.md`](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`, and bumped `CITATION.cff` to `2.35.4` (`2026-12-21`).

## [2.35.3] - 2026-12-21

### Added
- Added Indonesian Quantization VRAM Savings Summary Guide [`LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.id.md`](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.id.md), linked from `README.id.md`, and bumped `CITATION.cff` to `2.35.3` (`2026-12-21`).

## [2.35.2] - 2026-12-21

### Added
- Added Japanese Quantization VRAM Savings Summary Guide [`LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ja.md`](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`, and bumped `CITATION.cff` to `2.35.2` (`2026-12-21`).

## [2.35.1] - 2026-12-21

### Added
- Added Simplified Chinese Quantization VRAM Savings Summary Guide [`LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.zh.md`](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`, and bumped `CITATION.cff` to `2.35.1` (`2026-12-21`).

## [2.35.0] - 2026-12-21

### Added
- Generated 30-row derived quantization savings summary table [`open_llm_vram_quantization_savings_summary.csv`](./open_llm_vram_quantization_savings_summary.csv) & `.jsonl` measuring FP16→FP8 and FP16→INT4 total VRAM reductions and 24GB/48GB/80GB single-GPU fit gains across all 100 models and 4 parameter tiers at 8K/32K/128K context.
- Added English direct-answer guide [`LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.md`](./LLM-QUANTIZATION-SAVINGS-SUMMARY-GUIDE.md), linked from `README.md`, and bumped `CITATION.cff` to `2.35.0` (`2026-12-21`).

## [2.34.1] - 2026-12-20

### Added
- Added Simplified Chinese Single-GPU Max Context Summary Guide [`LLM-MAX-CONTEXT-SUMMARY-GUIDE.zh.md`](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`.

## [2.34.0] - 2026-12-20

### Added
- Generated 36-row derived single-GPU max context summary dataset (`open_llm_vram_max_context_summary.csv` and `open_llm_vram_max_context_summary.jsonl`) from `open_llm_vram_max_context_by_gpu.csv` (24GB/32GB/48GB/80GB/141GB/192GB × FP16/FP8/INT4 × FP16/FP8 KV cache).
- Added English direct-answer guide [`LLM-MAX-CONTEXT-SUMMARY-GUIDE.md`](./LLM-MAX-CONTEXT-SUMMARY-GUIDE.md), linked from `README.md`.
- Updated `CITATION.cff` to `2.34.0` (`2026-12-20`).

## [2.33.5] - 2026-12-20

### Added
- Added Hindi FP8 KV Cache Savings Summary Guide [`LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.hi.md`](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage).

## [2.33.4] - 2026-12-20

### Added
- Added Arabic FP8 KV Cache Savings Summary Guide [`LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ar.md`](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`.

## [2.33.3] - 2026-12-20

### Added
- Added Indonesian FP8 KV Cache Savings Summary Guide [`LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.id.md`](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.id.md), linked from `README.id.md`.

## [2.33.2] - 2026-12-20

### Added
- Added Japanese FP8 KV Cache Savings Summary Guide [`LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ja.md`](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`.

## [2.33.1] - 2026-12-20

### Added
- Added Simplified Chinese FP8 KV Cache Savings Summary Guide [`LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.zh.md`](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`.

## [2.33.0] - 2026-12-20

### Added
- Generated 18-row derived FP8 KV cache savings summary dataset (`open_llm_vram_fp8_kv_savings_summary.csv` and `open_llm_vram_fp8_kv_savings_summary.jsonl`) from `open_llm_vram_concurrency_fp8kv.csv` (concurrency=4, 32K & 128K context, GQA vs MLA vs all 100 models).
- Added English direct-answer guide [`LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.md`](./LLM-FP8-KV-SAVINGS-SUMMARY-GUIDE.md), linked from `README.md`.
- Updated `CITATION.cff` to `2.33.0` (`2026-12-20`).

## [2.32.6] - 2026-12-20

### Added
- Added Hindi Open-Weight LLM VRAM by Parameter Size Guide [`LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.hi.md`](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage for the parameter-tier summary series).

## [2.32.5] - 2026-12-20

### Added
- Added Hindi KV Cache Scaling Summary Guide [`LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.hi.md`](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.hi.md), linked from `README.hi.md` (completing 6-language coverage).

## [2.32.4] - 2026-12-20

### Added
- Added Arabic KV Cache Scaling Summary Guide [`LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ar.md`](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`.

## [2.32.3] - 2026-12-20

### Added
- Added Indonesian KV Cache Scaling Summary Guide [`LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.id.md`](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.id.md), linked from `README.id.md`.

## [2.32.2] - 2026-12-20

### Added
- Added Japanese KV Cache Scaling Summary Guide [`LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ja.md`](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`.

## [2.32.1] - 2026-12-20

### Added
- Added Simplified Chinese KV Cache Scaling Summary Guide [`LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.zh.md`](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`.

## [2.32.0] - 2026-12-20

### Added
- Generated 27-row derived KV cache scaling summary dataset (`open_llm_vram_kv_cache_scaling_summary.csv` and `open_llm_vram_kv_cache_scaling_summary.jsonl`) aggregating FP16 KV cache growth across GQA (93 models), MLA (7 models), and all 100 models at 8K/32K/128K context and FP16/FP8/INT4 precisions.
- Added English direct-answer guide [`LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.md`](./LLM-KV-CACHE-SCALING-SUMMARY-GUIDE.md), linked from `README.md`.
- Updated `CITATION.cff` to `2.32.0` (`2026-12-20`).

## [2.31.4] - 2026-12-18

### Added
- Added Arabic Open-Weight LLM VRAM by Parameter Size Guide [`LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ar.md`](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ar.md), linked from `README.ar.md`.

## [2.31.3] - 2026-12-18

### Added
- Added Indonesian Open-Weight LLM VRAM by Parameter Size Guide [`LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.id.md`](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.id.md), linked from `README.id.md`.

## [2.31.2] - 2026-12-18

### Added
- Added Japanese Open-Weight LLM VRAM by Parameter Size Guide [`LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ja.md`](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.ja.md), linked from `README.ja.md`.

## [2.31.1] - 2026-12-18

### Added
- Added Simplified Chinese Open-Weight LLM VRAM by Parameter Size Guide [`LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.zh.md`](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.zh.md), linked from `README.zh.md`.

## [2.31.0] - 2026-12-18

### Added
- Added 54-row parameter-tier VRAM summary table [`open_llm_vram_param_tier_summary.csv`](./open_llm_vram_param_tier_summary.csv) & `.jsonl` (6 parameter tiers from ≤4B to 300B–1T × 3 precisions × 3 contexts, derived directly from `open_llm_vram_dataset.csv`).
- Added English Open-Weight LLM VRAM by Parameter Size Guide [`LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.md`](./LLM-PARAM-TIER-VRAM-SUMMARY-GUIDE.md), linked from root `README.md`.

### Changed
- Updated `CITATION.cff` to `2.31.0` (`2026-12-18`).

## [2.30.5] - 2026-12-17

### Added
- Added Hindi DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) + V2-Lite VRAM Guide [`DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.hi.md`](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.hi.md) (completing 6-language parity for the DeepSeek-V3 & V3.1 guide; 228 localized guides total), linked from `README.hi.md`.

### Changed
- Synced `CITATION.cff` to `2.30.5` (`2026-12-17`).

## [2.30.4] - 2026-12-17

### Added
- Added Arabic DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) + V2-Lite VRAM Guide [`DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.ar.md`](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.ar.md), linked from `README.ar.md`.

## [2.30.3] - 2026-12-17

### Added
- Added Indonesian DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) + V2-Lite VRAM Guide [`DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.id.md`](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.id.md), linked from `README.id.md`.

## [2.30.2] - 2026-12-17

### Added
- Added Japanese DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) + V2-Lite VRAM Guide [`DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.ja.md`](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.ja.md), linked from `README.ja.md`.

## [2.30.1] - 2026-12-17

### Added
- Added Simplified Chinese DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) + V2-Lite VRAM Guide [`DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.zh.md`](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.zh.md), linked from `README.zh.md`.

## [2.30.0] - 2026-12-17

### Added
- Added English DeepSeek-V3 & DeepSeek-V3.1 (671B MoE, MLA) + V2-Lite VRAM Guide [`DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.md`](./DEEPSEEK-V3-VRAM-DEPLOYMENT-GUIDE.md) covering INT4/FP8/FP16 across 8K/32K/128K context lengths, linked from root `README.md`.

## [2.29.5] - 2026-12-17

### Added
- Added Hindi GLM-4.5 (355B MoE) & Kimi K2 (1T MoE, MLA) VRAM Guide [`GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.hi.md`](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.hi.md) (completing 6-language parity for the GLM-4.5 & Kimi K2 guide; 222 localized guides total), linked from `README.hi.md`.

## [2.29.4] - 2026-12-17

### Added
- Added Arabic GLM-4.5 (355B MoE) & Kimi K2 (1T MoE, MLA) VRAM Guide [`GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ar.md`](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.29.3] - 2026-12-17

### Added
- Added Indonesian GLM-4.5 (355B MoE) & Kimi K2 (1T MoE, MLA) VRAM Guide [`GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.id.md`](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.29.2] - 2026-12-17

### Added
- Added Japanese GLM-4.5 (355B MoE) & Kimi K2 (1T MoE, MLA) VRAM Guide [`GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ja.md`](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.29.1] - 2026-12-17

### Added
- Added Simplified Chinese GLM-4.5 (355B MoE) & Kimi K2 (1T MoE, MLA) VRAM Guide [`GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.zh.md`](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.29.0] - 2026-12-17

### Added
- Added English GLM-4.5 (355B MoE) & Kimi K2 (1T MoE, MLA) VRAM Guide [`GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.md`](./GLM-4-5-AND-KIMI-K2-VRAM-GUIDE.md) covering INT4/FP8/FP16 across 8K/32K/128K context lengths, linked from root `README.md`.

## [2.28.5] - 2026-12-17

### Added
- Added Hindi GPT-OSS-120B & GPT-OSS-20B VRAM Guide [`GPT-OSS-120B-AND-20B-VRAM-GUIDE.hi.md`](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.hi.md) (completing 6-language parity for the GPT-OSS-120B & 20B guide; 216 localized guides total), linked from `README.hi.md`.

## [2.28.4] - 2026-12-17

### Added
- Added Arabic GPT-OSS-120B & GPT-OSS-20B VRAM Guide [`GPT-OSS-120B-AND-20B-VRAM-GUIDE.ar.md`](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.28.3] - 2026-12-17

### Added
- Added Indonesian GPT-OSS-120B & GPT-OSS-20B VRAM Guide [`GPT-OSS-120B-AND-20B-VRAM-GUIDE.id.md`](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.28.2] - 2026-12-17

### Added
- Added Japanese GPT-OSS-120B & GPT-OSS-20B VRAM Guide [`GPT-OSS-120B-AND-20B-VRAM-GUIDE.ja.md`](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.28.1] - 2026-12-17

### Added
- Added Simplified Chinese GPT-OSS-120B & GPT-OSS-20B VRAM Guide [`GPT-OSS-120B-AND-20B-VRAM-GUIDE.zh.md`](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.28.0] - 2026-12-17

### Added
- Added English GPT-OSS-120B & GPT-OSS-20B VRAM Guide [`GPT-OSS-120B-AND-20B-VRAM-GUIDE.md`](./GPT-OSS-120B-AND-20B-VRAM-GUIDE.md) covering INT4/FP8/FP16 across 8K/32K/128K context lengths, linked from root `README.md`.

## [2.27.5] - 2026-12-17

### Added
- Added Hindi Single 48GB GPU LLM Guide (`RTX 4090 48GB` vs `L40S 48GB`) [`SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.hi.md`](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.hi.md) (completing 6-language parity for the Single 48GB GPU guide; 210 localized guides total), linked from `README.hi.md`.

## [2.27.4] - 2026-12-17

### Added
- Added Arabic Single 48GB GPU LLM Guide (`RTX 4090 48GB` vs `L40S 48GB`) [`SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.ar.md`](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.27.3] - 2026-12-17

### Added
- Added Indonesian Single 48GB GPU LLM Guide (`RTX 4090 48GB` vs `L40S 48GB`) [`SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.id.md`](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.27.2] - 2026-12-17

### Added
- Added Japanese Single 48GB GPU LLM Guide (`RTX 4090 48GB` vs `L40S 48GB`) [`SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.ja.md`](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.27.1] - 2026-12-17

### Added
- Added Simplified Chinese Single 48GB GPU LLM Guide (`RTX 4090 48GB` vs `L40S 48GB`) [`SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.zh.md`](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.27.0] - 2026-12-17

### Added
- Added English Single 48GB GPU LLM Guide (`RTX 4090 48GB` vs `L40S 48GB`) [`SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.md`](./SINGLE-GPU-48GB-4090-48GB-L40S-LLM-GUIDE.md) covering 27B–32B FP8 32K and 70B–72B INT4 8K sizing, linked from root `README.md`.

## [2.26.5] - 2026-12-17

### Added
- Added Hindi Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide [`SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.hi.md`](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.hi.md) (completing 6-language parity for the Single-GPU 3090/4090/5090 guide; 204 localized guides total), linked from `README.hi.md`.

## [2.26.4] - 2026-12-17

### Added
- Added Arabic Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide [`SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ar.md`](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.26.3] - 2026-12-17

### Added
- Added Indonesian Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide [`SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.id.md`](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.26.2] - 2026-12-17

### Added
- Added Japanese Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide [`SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ja.md`](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.26.1] - 2026-12-17

### Added
- Added Simplified Chinese Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide [`SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.zh.md`](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.26.0] - 2026-12-17

### Added
- Added English Single-GPU RTX 3090 (24GB) vs RTX 4090 (24GB) vs RTX 5090 (32GB) LLM Guide [`SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.md`](./SINGLE-GPU-RTX-3090-4090-5090-LLM-GUIDE.md) covering 8B–32B VRAM boundaries (+15 models unlocked at INT4 32K on 32GB RTX 5090), linked from root `README.md`.

## [2.25.5] - 2026-12-17

### Added
- Added Hindi 2× & 4× Datacenter GPU LLM Guide [`MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.hi.md`](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.hi.md) (completing 6-language parity for the 2×/4× Datacenter GPU guide; 198 localized guides total), linked from `README.hi.md`.

## [2.25.4] - 2026-12-17

### Added
- Added Arabic 2× & 4× Datacenter GPU LLM Guide [`MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.ar.md`](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.25.3] - 2026-12-17

### Added
- Added Indonesian 2× & 4× Datacenter GPU LLM Guide [`MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.id.md`](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.25.2] - 2026-12-17

### Added
- Added Japanese 2× & 4× Datacenter GPU LLM Guide [`MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.ja.md`](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.25.1] - 2026-12-17

### Added
- Added Simplified Chinese 2× & 4× Datacenter GPU LLM Guide [`MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.zh.md`](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.25.0] - 2026-12-17

### Added
- Added 117-row Multi-GPU Fit Matrix [`open_llm_vram_multi_gpu_fit_matrix.csv`](./open_llm_vram_multi_gpu_fit_matrix.csv) & `.jsonl` (13 multi-GPU cluster tiers from 48 GB to 1,536 GB × 3 precisions × 3 contexts, directly computed from `open_llm_vram_dataset.csv`).
- Added English 2× & 4× Datacenter GPU LLM Guide [`MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.md`](./MULTI-GPU-2X-4X-A100-H100-H200-LLM-GUIDE.md) covering 160 GB–768 GB tiers (including DeepSeek-R1/V3 671B FP8 128K on 4× B200), linked from root `README.md`.

### Changed
- Updated `CITATION.cff` to `2.25.0` (`2026-12-17`).

## [2.24.5] - 2026-12-16

### Added
- Added Hindi Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide [`MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.hi.md`](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.hi.md) (completing 6-language parity for the Multi-GPU 4090/5090 guide; 192 localized guides total), linked from `README.hi.md`.

### Changed
- Updated `CITATION.cff` to `2.24.5` (`2026-12-16`).

## [2.24.4] - 2026-12-16

### Added
- Added Arabic Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide [`MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ar.md`](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.24.3] - 2026-12-16

### Added
- Added Indonesian Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide [`MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.id.md`](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.24.2] - 2026-12-16

### Added
- Added Japanese Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide [`MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ja.md`](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.24.1] - 2026-12-16

### Added
- Added Simplified Chinese Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide [`MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.zh.md`](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.24.0] - 2026-12-16

### Added
- Added English Multi-GPU RTX 4090 (24GB/48GB) vs RTX 5090 (32GB) LLM Guide [`MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.md`](./MULTI-GPU-CONSUMER-4090-5090-LLM-GUIDE.md) covering 7 multi-GPU tiers from 48 GB to 384 GB (up to 99/100 models in INT4 128K on 8× RTX 4090 48GB), linked from root `README.md`.

## [2.23.5] - 2026-12-16

### Added
- Added Hindi 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide [`CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md`](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.hi.md) (completing 6-language parity for the 8× Cluster guide; 186 localized guides total), linked from `README.hi.md`.

## [2.23.4] - 2026-12-16

### Added
- Added Arabic 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide [`CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md`](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.23.3] - 2026-12-16

### Added
- Added Indonesian 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide [`CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md`](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.23.2] - 2026-12-16

### Added
- Added Japanese 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide [`CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md`](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.23.1] - 2026-12-16

### Added
- Added Simplified Chinese 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide [`CLUSTER-8X-H100-H200-B200-LLM-GUIDE.zh.md`](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.23.0] - 2026-12-16

### Added
- Added English 8× H100 vs 8× H200 vs 8× B200 Cluster LLM Guide [`CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md`](./CLUSTER-8X-H100-H200-B200-LLM-GUIDE.md) covering exact 100-model fit counts across 640 GB / 1,128 GB / 1,536 GB 8-GPU nodes and 235B–1T frontier models (DeepSeek-R1/V3, Kimi K2, Qwen3-Coder-480B-A35B, Llama 3.1 405B, Llama 4 Maverick, GLM-4.5, Qwen3-235B-A22B), linked from root `README.md`.

## [2.22.5] - 2026-12-16
- Added Hindi Single 192GB B200 GPU LLM guide (`SINGLE-GPU-192GB-B200-LLM-GUIDE.hi.md`, completing 6-language parity for the Single 192GB B200 guide; 180 localized guides total) and linked it in `README.hi.md`.

## [2.22.4] - 2026-12-16
- Added Arabic Single 192GB B200 GPU LLM guide (`SINGLE-GPU-192GB-B200-LLM-GUIDE.ar.md`) and linked it in `README.ar.md`.

## [2.22.3] - 2026-12-16
- Added Indonesian Single 192GB B200 GPU LLM guide (`SINGLE-GPU-192GB-B200-LLM-GUIDE.id.md`) and linked it in `README.id.md`.

## [2.22.2] - 2026-12-16

### Added
- Added Japanese Single 192GB B200 GPU LLM Guide [`SINGLE-GPU-192GB-B200-LLM-GUIDE.ja.md`](./SINGLE-GPU-192GB-B200-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.22.1] - 2026-12-16

### Added
- Added Simplified Chinese Single 192GB B200 GPU LLM Guide [`SINGLE-GPU-192GB-B200-LLM-GUIDE.zh.md`](./SINGLE-GPU-192GB-B200-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.22.0] - 2026-12-16

### Added
- Added English Single 192GB B200 GPU LLM Guide [`SINGLE-GPU-192GB-B200-LLM-GUIDE.md`](./SINGLE-GPU-192GB-B200-LLM-GUIDE.md) with exact 100-model fit counts (92/100 INT4 8K, 90/100 FP8 128K, 85/100 FP16 32K) and 70B–235B sizing matrix, linked from root `README.md`.

## [2.21.0] - 2026-12-16

### Added
- Added 54-row Single-GPU Fit Matrix [`open_llm_vram_single_gpu_fit_matrix.csv`](./open_llm_vram_single_gpu_fit_matrix.csv) & `.jsonl` (6 single-GPU tiers 24GB–192GB × 3 precisions × 3 contexts, directly computed from `open_llm_vram_dataset.csv`).
- Added Hindi Single 141GB H200 GPU LLM Guide [`SINGLE-GPU-141GB-H200-LLM-GUIDE.hi.md`](./SINGLE-GPU-141GB-H200-LLM-GUIDE.hi.md), linked from `README.hi.md` (completes 6-language parity for `SINGLE-GPU-141GB-H200-LLM-GUIDE`, 174 localized guides across 29 core guides).

### Changed
- Updated `CITATION.cff` to `2.21.0` (`2026-12-16`).

## [2.20.4] - 2026-12-15

### Added
- Added Arabic Single 141GB H200 GPU LLM Guide [`SINGLE-GPU-141GB-H200-LLM-GUIDE.ar.md`](./SINGLE-GPU-141GB-H200-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.20.3] - 2026-12-15

### Added
- Added Indonesian Single 141GB H200 GPU LLM Guide [`SINGLE-GPU-141GB-H200-LLM-GUIDE.id.md`](./SINGLE-GPU-141GB-H200-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.20.2] - 2026-12-15

### Added
- Added Japanese Single 141GB H200 GPU LLM Guide [`SINGLE-GPU-141GB-H200-LLM-GUIDE.ja.md`](./SINGLE-GPU-141GB-H200-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.20.1] - 2026-12-15

### Added
- Added Simplified Chinese Single 141GB H200 GPU LLM Guide [`SINGLE-GPU-141GB-H200-LLM-GUIDE.zh.md`](./SINGLE-GPU-141GB-H200-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.20.0] - 2026-12-15

### Added
- Added English Single 141GB H200 GPU LLM Guide [`SINGLE-GPU-141GB-H200-LLM-GUIDE.md`](./SINGLE-GPU-141GB-H200-LLM-GUIDE.md) with exact 100-model fit counts (91/100 INT4 8K, 89/100 FP8 8K, 88/100 FP8 128K) and 70B–235B sizing matrix, linked from root `README.md`.

## [2.19.5] - 2026-12-15

### Added
- Added Hindi Single 80GB GPU LLM Guide (A100 80GB vs H100 80GB) [`SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.hi.md`](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.hi.md), linked from `README.hi.md` (completes 6-language parity for `SINGLE-GPU-80GB-A100-H100-LLM-GUIDE`, 168 localized guides across 28 core guides).

## [2.19.4] - 2026-12-15

### Added
- Added Arabic Single 80GB GPU LLM Guide (A100 80GB vs H100 80GB) [`SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ar.md`](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.19.3] - 2026-12-15

### Added
- Added Indonesian Single 80GB GPU LLM Guide (A100 80GB vs H100 80GB) [`SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.id.md`](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.19.2] - 2026-12-15

### Added
- Added Japanese Single 80GB GPU LLM Guide (A100 80GB vs H100 80GB) [`SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ja.md`](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.19.1] - 2026-12-15

### Added
- Added Simplified Chinese Single 80GB GPU LLM Guide (A100 80GB vs H100 80GB) [`SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.zh.md`](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.19.0] - 2026-12-15

### Added
- Added English Single 80GB GPU LLM Guide (A100 80GB vs H100 80GB) [`SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.md`](./SINGLE-GPU-80GB-A100-H100-LLM-GUIDE.md) with exact 100-model fit counts (90/100 INT4 8K, 83/100 FP8 8K, 75/100 FP16 8K) and 27B–141B sizing matrix, linked from root `README.md`.

## [2.18.5] - 2026-12-15

### Added
- Added Hindi Gemma 3 & Mistral / Mixtral Full Family VRAM & GPU Deployment Guide [`GEMMA-3-AND-MISTRAL-VRAM-GUIDE.hi.md`](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.hi.md), linked from `README.hi.md` (completes 6-language parity for `GEMMA-3-AND-MISTRAL-VRAM-GUIDE`, 162 localized guides across 27 core guides).

## [2.18.4] - 2026-12-15

### Added
- Added Arabic Gemma 3 & Mistral / Mixtral Full Family VRAM & GPU Deployment Guide [`GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ar.md`](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.18.3] - 2026-12-15

### Added
- Added Indonesian Gemma 3 & Mistral / Mixtral Full Family VRAM & GPU Deployment Guide [`GEMMA-3-AND-MISTRAL-VRAM-GUIDE.id.md`](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.18.2] - 2026-12-15

### Added
- Added Japanese Gemma 3 & Mistral / Mixtral Full Family VRAM & GPU Deployment Guide [`GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ja.md`](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.18.1] - 2026-12-15

### Added
- Added Simplified Chinese Gemma 3 & Mistral / Mixtral Full Family VRAM & GPU Deployment Guide [`GEMMA-3-AND-MISTRAL-VRAM-GUIDE.zh.md`](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.18.0] - 2026-12-15

### Added
- Added English Gemma 3 & Mistral / Mixtral Full Family VRAM & GPU Deployment Guide [`GEMMA-3-AND-MISTRAL-VRAM-GUIDE.md`](./GEMMA-3-AND-MISTRAL-VRAM-GUIDE.md) covering Gemma 3 4B/12B/27B and Mistral/Mixtral 7B–141B MoE, linked from root `README.md`.

## [2.17.5] - 2026-12-15

### Added
- Added Hindi Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide [`LLAMA-3-AND-4-VRAM-GUIDE.hi.md`](./LLAMA-3-AND-4-VRAM-GUIDE.hi.md), linked from `README.hi.md` (completes 6-language parity for `LLAMA-3-AND-4-VRAM-GUIDE`, 156 localized guides across 26 core guides).

## [2.17.4] - 2026-12-15

### Added
- Added Arabic Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide [`LLAMA-3-AND-4-VRAM-GUIDE.ar.md`](./LLAMA-3-AND-4-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.17.3] - 2026-12-15

### Added
- Added Indonesian Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide [`LLAMA-3-AND-4-VRAM-GUIDE.id.md`](./LLAMA-3-AND-4-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.17.2] - 2026-12-15

### Added
- Added Japanese Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide [`LLAMA-3-AND-4-VRAM-GUIDE.ja.md`](./LLAMA-3-AND-4-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.17.1] - 2026-12-15

### Added
- Added Simplified Chinese Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide [`LLAMA-3-AND-4-VRAM-GUIDE.zh.md`](./LLAMA-3-AND-4-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.17.0] - 2026-12-15

### Added
- Added English Llama 3 & Llama 4 Full Family VRAM & GPU Deployment Guide [`LLAMA-3-AND-4-VRAM-GUIDE.md`](./LLAMA-3-AND-4-VRAM-GUIDE.md) covering Llama 3.2 1B/3B, Llama 3.1 8B/405B, Llama 3.3 70B, and Llama 4 Scout/Maverick MoE, linked from root `README.md`.

## [2.16.5] - 2026-12-15

### Added
- Added Hindi Qwen3 Full Family VRAM & GPU Deployment Guide [`QWEN3-FAMILY-VRAM-GUIDE.hi.md`](./QWEN3-FAMILY-VRAM-GUIDE.hi.md), linked from `README.hi.md` (completes 6-language parity for `QWEN3-FAMILY-VRAM-GUIDE`, 150 localized guides across 25 core guides).

## [2.16.4] - 2026-12-15

### Added
- Added Arabic Qwen3 Full Family VRAM & GPU Deployment Guide [`QWEN3-FAMILY-VRAM-GUIDE.ar.md`](./QWEN3-FAMILY-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.16.3] - 2026-12-15

### Added
- Added Indonesian Qwen3 Full Family VRAM & GPU Deployment Guide [`QWEN3-FAMILY-VRAM-GUIDE.id.md`](./QWEN3-FAMILY-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.16.2] - 2026-12-15

### Added
- Added Japanese Qwen3 Full Family VRAM & GPU Deployment Guide [`QWEN3-FAMILY-VRAM-GUIDE.ja.md`](./QWEN3-FAMILY-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.16.1] - 2026-12-15

### Added
- Added Simplified Chinese Qwen3 Full Family VRAM & GPU Deployment Guide [`QWEN3-FAMILY-VRAM-GUIDE.zh.md`](./QWEN3-FAMILY-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.16.0] - 2026-12-15

### Added
- Added Qwen3 Full Family VRAM & GPU Deployment Guide [`QWEN3-FAMILY-VRAM-GUIDE.md`](./QWEN3-FAMILY-VRAM-GUIDE.md) covering Dense (4B–32B) & MoE (30B-A3B, 235B-A22B, Coder-480B-A35B), linked from `README.md`.

## [2.15.5] - 2026-12-15

### Added
- Added Hindi DeepSeek-R1 Full Family VRAM & GPU Deployment Guide [`DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.hi.md`](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.hi.md), completing 6-language parity (EN/ZH/JA/ID/AR/HI) for `DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE` (144 localized guides across 24 core guides), linked from `README.hi.md`.

## [2.15.4] - 2026-12-15

### Added
- Added Arabic DeepSeek-R1 Full Family VRAM & GPU Deployment Guide [`DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ar.md`](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ar.md), linked from `README.ar.md`.

## [2.15.3] - 2026-12-15

### Added
- Added Indonesian DeepSeek-R1 Full Family VRAM & GPU Deployment Guide [`DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.id.md`](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.id.md), linked from `README.id.md`.

## [2.15.2] - 2026-12-15

### Added
- Added Japanese DeepSeek-R1 Full Family VRAM & GPU Deployment Guide [`DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ja.md`](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.ja.md), linked from `README.ja.md`.

## [2.15.1] - 2026-12-15

### Added
- Added Simplified Chinese DeepSeek-R1 Full Family VRAM & GPU Deployment Guide [`DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.zh.md`](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.zh.md), linked from `README.zh.md`.

## [2.15.0] - 2026-12-15

### Added
- Added DeepSeek-R1 Full Family VRAM & GPU Deployment Guide [`DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.md`](./DEEPSEEK-R1-VRAM-DEPLOYMENT-GUIDE.md) covering 1.5B–671B (DeepSeek-R1 / R1-0528 & Distill 7B/8B/14B/32B/70B), linked from `README.md`.

## [2.14.5] - 2026-12-15

### Added
- Added Hindi GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp [`GGUF-Q4-Q8-VRAM-GUIDE.hi.md`](./GGUF-Q4-Q8-VRAM-GUIDE.hi.md), completing 6-language parity (EN/ZH/JA/ID/AR/HI) for `GGUF-Q4-Q8-VRAM-GUIDE` (138 localized guides across 23 core guides), linked from `README.hi.md`.

## [2.14.4] - 2026-12-15

### Added
- Added Arabic GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp [`GGUF-Q4-Q8-VRAM-GUIDE.ar.md`](./GGUF-Q4-Q8-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.14.3] - 2026-12-15

### Added
- Added Indonesian GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp [`GGUF-Q4-Q8-VRAM-GUIDE.id.md`](./GGUF-Q4-Q8-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.14.2] - 2026-12-15

### Added
- Added Japanese GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp [`GGUF-Q4-Q8-VRAM-GUIDE.ja.md`](./GGUF-Q4-Q8-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.14.1] - 2026-12-15

### Added
- Added Simplified Chinese GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp [`GGUF-Q4-Q8-VRAM-GUIDE.zh.md`](./GGUF-Q4-Q8-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.14.0] - 2026-12-15

### Added
- Added GGUF Q4 vs Q8 vs FP16 LLM VRAM Guide for Ollama & llama.cpp [`GGUF-Q4-Q8-VRAM-GUIDE.md`](./GGUF-Q4-Q8-VRAM-GUIDE.md) covering 8B–70B models at 8K/32K context, linked from `README.md`.

## [2.13.5] - 2026-12-15

### Added
- Added Hindi FP8 vs FP16 KV Cache VRAM Savings Benchmark [`FP8-KV-CACHE-SAVINGS-BENCHMARK.hi.md`](./FP8-KV-CACHE-SAVINGS-BENCHMARK.hi.md), completing 6-language parity (EN/ZH/JA/ID/AR/HI) for `FP8-KV-CACHE-SAVINGS-BENCHMARK` (132 localized guides across 22 core guides), linked from `README.hi.md`.

## [2.13.4] - 2026-12-15

### Added
- Added Arabic FP8 vs FP16 KV Cache VRAM Savings Benchmark [`FP8-KV-CACHE-SAVINGS-BENCHMARK.ar.md`](./FP8-KV-CACHE-SAVINGS-BENCHMARK.ar.md), linked from `README.ar.md`.

## [2.13.3] - 2026-12-15

### Added
- Added Indonesian FP8 vs FP16 KV Cache VRAM Savings Benchmark [`FP8-KV-CACHE-SAVINGS-BENCHMARK.id.md`](./FP8-KV-CACHE-SAVINGS-BENCHMARK.id.md), linked from `README.id.md`.

## [2.13.2] - 2026-12-15

### Added
- Added Japanese FP8 vs FP16 KV Cache VRAM Savings Benchmark [`FP8-KV-CACHE-SAVINGS-BENCHMARK.ja.md`](./FP8-KV-CACHE-SAVINGS-BENCHMARK.ja.md), linked from `README.ja.md`.

## [2.13.1] - 2026-12-15

### Added
- Added Simplified Chinese FP8 vs FP16 KV Cache VRAM Savings Benchmark [`FP8-KV-CACHE-SAVINGS-BENCHMARK.zh.md`](./FP8-KV-CACHE-SAVINGS-BENCHMARK.zh.md), linked from `README.zh.md`.

## [2.13.0] - 2026-12-15

### Added
- Added concurrency=4 FP8 vs FP16 KV cache single-GPU fit summary dataset [`open_llm_vram_concurrency_summary.csv`](./open_llm_vram_concurrency_summary.csv) and [`open_llm_vram_concurrency_summary.jsonl`](./open_llm_vram_concurrency_summary.jsonl) (36 rows: 6 GPU tiers × 3 precisions × 2 contexts).
- Added [`FP8-KV-CACHE-SAVINGS-BENCHMARK.md`](./FP8-KV-CACHE-SAVINGS-BENCHMARK.md) quantifying extra open-weight LLMs unlocked on 1× GPU by FP8 KV cache (+20 on 24GB 32K INT4, +21 on 80GB 128K FP8), linked from `README.md`.

### Changed
- Updated `CITATION.cff` to `2.13.0` (`2026-12-15`).

## [2.12.5] - 2026-12-14

### Added
- Added Hindi Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide [`BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.hi.md`](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.hi.md), completing 6-language parity (EN/ZH/JA/ID/AR/HI) for `BATCH-CONCURRENCY-VRAM-SCALING-GUIDE` (126 localized guides across 21 core guides), linked from `README.hi.md`.

## [2.12.4] - 2026-12-14

### Added
- Added Arabic Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide [`BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ar.md`](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ar.md), linked from `README.ar.md`.

## [2.12.3] - 2026-12-14

### Added
- Added Indonesian Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide [`BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.id.md`](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.id.md), linked from `README.id.md`.

## [2.12.2] - 2026-12-14

### Added
- Added Japanese Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide [`BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ja.md`](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.ja.md), linked from `README.ja.md`.

## [2.12.1] - 2026-12-14

### Added
- Added Simplified Chinese Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide [`BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.zh.md`](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.zh.md), linked from `README.zh.md`.

## [2.12.0] - 2026-12-14

### Added
- Added Multi-User Concurrency & Batch Size LLM VRAM Scaling Guide [`BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.md`](./BATCH-CONCURRENCY-VRAM-SCALING-GUIDE.md) comparing `concurrency=1` vs `concurrency=4` (FP16 vs FP8 KV cache) from `open_llm_vram_concurrency_fp8kv.csv`, linked from `README.md`.

## [2.11.5] - 2026-12-14

### Added
- Added Hindi L40S (48GB) open-weight LLM VRAM sizing guide [`L40S-48GB-LLM-VRAM-GUIDE.hi.md`](./L40S-48GB-LLM-VRAM-GUIDE.hi.md), completing 6-language parity (EN/ZH/JA/ID/AR/HI) for `L40S-48GB-LLM-VRAM-GUIDE` (120 localized guides total), linked from `README.hi.md`.

## [2.11.4] - 2026-12-14

### Added
- Added Arabic L40S (48GB) open-weight LLM VRAM sizing guide [`L40S-48GB-LLM-VRAM-GUIDE.ar.md`](./L40S-48GB-LLM-VRAM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.11.3] - 2026-12-14

### Added
- Added Indonesian L40S (48GB) open-weight LLM VRAM sizing guide [`L40S-48GB-LLM-VRAM-GUIDE.id.md`](./L40S-48GB-LLM-VRAM-GUIDE.id.md), linked from `README.id.md`.

## [2.11.2] - 2026-12-14

### Added
- Added Japanese L40S (48GB) open-weight LLM VRAM sizing guide [`L40S-48GB-LLM-VRAM-GUIDE.ja.md`](./L40S-48GB-LLM-VRAM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.11.1] - 2026-12-14

### Added
- Added Simplified Chinese L40S (48GB) open-weight LLM VRAM sizing guide [`L40S-48GB-LLM-VRAM-GUIDE.zh.md`](./L40S-48GB-LLM-VRAM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.11.0] - 2026-12-14

### Added
- Added L40S (48GB) open-weight LLM VRAM sizing guide [`L40S-48GB-LLM-VRAM-GUIDE.md`](./L40S-48GB-LLM-VRAM-GUIDE.md) covering 48GB single-GPU coverage (85/100 at 8K INT4, 75/100 at 32K FP8) and 27B–72B sweet spots, linked from `README.md`.

## [2.10.5] - 2026-12-14

### Added
- Added Hindi Data Center GPU sizing guide [`DATACENTER-GPU-H100-H200-B200-GUIDE.hi.md`](./DATACENTER-GPU-H100-H200-B200-GUIDE.hi.md) (H100 80GB vs H200 141GB vs B200 192GB), completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI)** for `DATACENTER-GPU-H100-H200-B200-GUIDE` (**114 localized guides total** across 19 core guides), linked from `README.hi.md`.

## [2.10.4] - 2026-12-14

### Added
- Added Arabic Data Center GPU sizing guide [`DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md`](./DATACENTER-GPU-H100-H200-B200-GUIDE.ar.md) (H100 80GB vs H200 141GB vs B200 192GB), linked from `README.ar.md`.

## [2.10.3] - 2026-12-14

### Added
- Added Indonesian Data Center GPU sizing guide [`DATACENTER-GPU-H100-H200-B200-GUIDE.id.md`](./DATACENTER-GPU-H100-H200-B200-GUIDE.id.md) (H100 80GB vs H200 141GB vs B200 192GB), linked from `README.id.md`.

## [2.10.2] - 2026-12-14

### Added
- Added Japanese Data Center GPU sizing guide [`DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md`](./DATACENTER-GPU-H100-H200-B200-GUIDE.ja.md) (H100 80GB vs H200 141GB vs B200 192GB), linked from `README.ja.md`.

## [2.10.1] - 2026-12-14

### Added
- Added Simplified Chinese Data Center GPU sizing guide [`DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md`](./DATACENTER-GPU-H100-H200-B200-GUIDE.zh.md) (H100 80GB vs H200 141GB vs B200 192GB), linked from `README.zh.md`.

## [2.10.0] - 2026-12-14

### Added
- Added Data Center GPU sizing guide [`DATACENTER-GPU-H100-H200-B200-GUIDE.md`](./DATACENTER-GPU-H100-H200-B200-GUIDE.md) comparing 80GB (H100/A100) vs 141GB (H200) vs 192GB (B200) single-card & multi-card coverage, linked from `README.md`.

## [2.9.5] - 2026-12-14

### Added
- Added Hindi 24GB vs 32GB consumer GPU (RTX 4090 / RTX 5090) LLM sizing guide [`CONSUMER-GPU-24GB-32GB-LLM-GUIDE.hi.md`](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.hi.md), completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI)** for `CONSUMER-GPU-24GB-32GB-LLM-GUIDE` (**108 localized guides total** across 18 core guides), linked from `README.hi.md`.

## [2.9.4] - 2026-12-14

### Added
- Added Arabic 24GB vs 32GB consumer GPU (RTX 4090 / RTX 5090) LLM sizing guide [`CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ar.md`](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.9.3] - 2026-12-14

### Added
- Added Indonesian 24GB vs 32GB consumer GPU (RTX 4090 / RTX 5090) LLM sizing guide [`CONSUMER-GPU-24GB-32GB-LLM-GUIDE.id.md`](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.id.md), linked from `README.id.md`.

## [2.9.2] - 2026-12-14

### Added
- Added Japanese 24GB vs 32GB consumer GPU (RTX 4090 / RTX 5090) LLM sizing guide [`CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ja.md`](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.9.1] - 2026-12-14

### Added
- Added Simplified Chinese 24GB vs 32GB consumer GPU (RTX 4090 / RTX 5090) LLM sizing guide [`CONSUMER-GPU-24GB-32GB-LLM-GUIDE.zh.md`](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.9.0] - 2026-12-14

### Added
- Added 24GB vs 32GB consumer GPU (RTX 4090 / RTX 5090) open-weight LLM sizing guide [`CONSUMER-GPU-24GB-32GB-LLM-GUIDE.md`](./CONSUMER-GPU-24GB-32GB-LLM-GUIDE.md) backed by `open_llm_vram_gpu_fit_summary.csv` and `open_llm_vram_dataset.csv`, linked from `README.md`.

## [2.8.5] - 2026-12-14

### Added
- Added Hindi flagship open-weight LLM VRAM comparison guide [`FLAGSHIP-LLM-VRAM-COMPARISON.hi.md`](./FLAGSHIP-LLM-VRAM-COMPARISON.hi.md), completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI)** for `FLAGSHIP-LLM-VRAM-COMPARISON` (**102 localized guides total** across 17 core guides), linked from `README.hi.md`.

## [2.8.4] - 2026-12-14

### Added
- Added Arabic flagship open-weight LLM VRAM comparison guide [`FLAGSHIP-LLM-VRAM-COMPARISON.ar.md`](./FLAGSHIP-LLM-VRAM-COMPARISON.ar.md), linked from `README.ar.md`.

## [2.8.3] - 2026-12-14

### Added
- Added Indonesian flagship open-weight LLM VRAM comparison guide [`FLAGSHIP-LLM-VRAM-COMPARISON.id.md`](./FLAGSHIP-LLM-VRAM-COMPARISON.id.md), linked from `README.id.md`.

## [2.8.2] - 2026-12-14

### Added
- Added Japanese flagship open-weight LLM VRAM comparison guide [`FLAGSHIP-LLM-VRAM-COMPARISON.ja.md`](./FLAGSHIP-LLM-VRAM-COMPARISON.ja.md), linked from `README.ja.md`.

## [2.8.1] - 2026-12-14

### Added
- Added Simplified Chinese flagship open-weight LLM VRAM comparison guide [`FLAGSHIP-LLM-VRAM-COMPARISON.zh.md`](./FLAGSHIP-LLM-VRAM-COMPARISON.zh.md), linked from `README.zh.md`.

## [2.8.0] - 2026-12-14

### Added
- Added flagship open-weight LLM VRAM head-to-head comparison guide [`FLAGSHIP-LLM-VRAM-COMPARISON.md`](./FLAGSHIP-LLM-VRAM-COMPARISON.md) (DeepSeek-R1 vs Qwen3-235B vs Llama 3.3 70B vs Gemma 3 27B across 8K/32K/128K and INT4/FP8/FP16), linked from `README.md`.

## [2.7.5] - 2026-12-14

### Added
- Added Hindi Multi-GPU Tensor Parallelism (`TP=2/4/8`) VRAM splitting & sizing guide [`MULTI-GPU-TENSOR-PARALLELISM-GUIDE.hi.md`](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.hi.md), completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI)** for `MULTI-GPU-TENSOR-PARALLELISM-GUIDE` (96 localized guides total), linked from `README.hi.md`.

## [2.7.4] - 2026-12-14

### Added
- Added Arabic Multi-GPU Tensor Parallelism (`TP=2/4/8`) VRAM splitting & sizing guide [`MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ar.md`](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ar.md), linked from `README.ar.md`.

## [2.7.3] - 2026-12-14

### Added
- Added Indonesian Multi-GPU Tensor Parallelism (`TP=2/4/8`) VRAM splitting & sizing guide [`MULTI-GPU-TENSOR-PARALLELISM-GUIDE.id.md`](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.id.md), linked from `README.id.md`.

## [2.7.2] - 2026-12-14

### Added
- Added Japanese Multi-GPU Tensor Parallelism (`TP=2/4/8`) VRAM splitting & sizing guide [`MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ja.md`](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.ja.md), linked from `README.ja.md`.

## [2.7.1] - 2026-12-14

### Added
- Added Simplified Chinese Multi-GPU Tensor Parallelism (`TP=2/4/8`) VRAM splitting & sizing guide [`MULTI-GPU-TENSOR-PARALLELISM-GUIDE.zh.md`](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.zh.md), linked from `README.zh.md`.

## [2.7.0] - 2026-12-14

### Added
- Added Multi-GPU Tensor Parallelism (`TP=2/4/8`) VRAM splitting & sizing guide [`MULTI-GPU-TENSOR-PARALLELISM-GUIDE.md`](./MULTI-GPU-TENSOR-PARALLELISM-GUIDE.md) backed by exact 32K rows from `open_llm_vram_multi_gpu.csv` (70B/235B/405B/671B), linked from `README.md`.

## [2.6.5] - 2026-12-14

### Added
- Added Hindi CUDA OOM troubleshooting & engine tuning guide [`VRAM-OOM-TROUBLESHOOTING-GUIDE.hi.md`](./VRAM-OOM-TROUBLESHOOTING-GUIDE.hi.md), completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI)** for `VRAM-OOM-TROUBLESHOOTING-GUIDE` (90 localized guides total), linked from `README.hi.md`.

## [2.6.4] - 2026-12-14

### Added
- Added Arabic CUDA OOM troubleshooting & engine tuning guide [`VRAM-OOM-TROUBLESHOOTING-GUIDE.ar.md`](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ar.md), linked from `README.ar.md`.

## [2.6.3] - 2026-12-14

### Added
- Added Indonesian CUDA OOM troubleshooting & engine tuning guide [`VRAM-OOM-TROUBLESHOOTING-GUIDE.id.md`](./VRAM-OOM-TROUBLESHOOTING-GUIDE.id.md), linked from `README.id.md`.

## [2.6.2] - 2026-12-14

### Added
- Added Japanese CUDA OOM troubleshooting & engine tuning guide [`VRAM-OOM-TROUBLESHOOTING-GUIDE.ja.md`](./VRAM-OOM-TROUBLESHOOTING-GUIDE.ja.md), linked from `README.ja.md`.

## [2.6.1] - 2026-12-14

### Added
- Added Simplified Chinese CUDA OOM troubleshooting & engine tuning guide [`VRAM-OOM-TROUBLESHOOTING-GUIDE.zh.md`](./VRAM-OOM-TROUBLESHOOTING-GUIDE.zh.md), linked from `README.zh.md`.

## [2.6.0] - 2026-12-14

### Added
- Added CUDA OOM troubleshooting & vLLM/SGLang/Ollama parameter tuning guide [`VRAM-OOM-TROUBLESHOOTING-GUIDE.md`](./VRAM-OOM-TROUBLESHOOTING-GUIDE.md) backed by exact 100-model dataset numbers, linked from `README.md`.

## [2.5.5] - 2026-12-14

### Added
- Added Hindi AI Citation FAQ [`AI-CITATION-FAQ.hi.md`](./AI-CITATION-FAQ.hi.md) covering top 10 LLM VRAM questions and 6-tier GPU coverage summary, completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI)** for `AI-CITATION-FAQ` (84 localized guides total), linked from `README.hi.md`.

## [2.5.4] - 2026-12-14

### Added
- Added Arabic AI Citation FAQ [`AI-CITATION-FAQ.ar.md`](./AI-CITATION-FAQ.ar.md) covering top 10 LLM VRAM questions and 6-tier GPU coverage summary, linked from `README.ar.md`.

## [2.5.3] - 2026-12-14

### Added
- Added Bahasa Indonesia AI Citation FAQ [`AI-CITATION-FAQ.id.md`](./AI-CITATION-FAQ.id.md) covering top 10 LLM VRAM questions and 6-tier GPU coverage summary, linked from `README.id.md`.

## [2.5.2] - 2026-12-14

### Added
- Added Japanese AI Citation FAQ [`AI-CITATION-FAQ.ja.md`](./AI-CITATION-FAQ.ja.md) covering top 10 LLM VRAM questions and 6-tier GPU coverage summary, linked from `README.ja.md`.

## [2.5.1] - 2026-12-14

### Added
- Added Simplified Chinese AI Citation FAQ [`AI-CITATION-FAQ.zh.md`](./AI-CITATION-FAQ.zh.md) covering top 10 LLM VRAM questions and 6-tier GPU coverage summary, linked from `README.zh.md`.

## [2.5.0] - 2026-12-14

### Added
- Added machine-readable GPU-tier fit summary table [`open_llm_vram_gpu_fit_summary.csv`](./open_llm_vram_gpu_fit_summary.csv) and [`open_llm_vram_gpu_fit_summary.jsonl`](./open_llm_vram_gpu_fit_summary.jsonl) (54 rows: 6 single-GPU tiers × 3 precisions × 3 context lengths, computed directly from `open_llm_vram_dataset.csv`).
- Added [`AI-CITATION-FAQ.md`](./AI-CITATION-FAQ.md) answering the top 10 most-asked open-weight LLM VRAM questions with exact dataset figures.

### Changed
- Updated `CITATION.cff` (`2.5.0`, `2026-12-14`) and root `README.md` to index the new GPU-tier fit summary and AI Citation FAQ.

## [2.4.0] - 2026-12-13

### Changed
- Milestone release **v2.4.0**: updated `CITATION.cff` (`2.4.0`) and root `README.md` to reflect **100% 6-language parity** across all 13 direct-answer guides (**78 localized guides** across EN/ZH/JA/ID/AR/HI) alongside 2,800 reproducible dataset rows (CSV/JSONL/Parquet).

## [2.3.9] - 2026-12-13

### Added
- Added Hindi Vision-Language Model (VLM) VRAM guide [`VLM-VRAM-GUIDE.hi.md`](./VLM-VRAM-GUIDE.hi.md) covering 12 open-weight VLMs (4B–400B) at 8K/32K context, completing **100% 6-language parity (EN/ZH/JA/ID/AR/HI) across all 13 direct-answer guides (78 guides total)**, linked from `README.hi.md`.

## [2.3.8] - 2026-12-13

### Added
- Added Arabic Vision-Language Model (VLM) VRAM guide [`VLM-VRAM-GUIDE.ar.md`](./VLM-VRAM-GUIDE.ar.md) covering 12 open-weight VLMs (4B–400B) at 8K/32K context, completing 100% Arabic parity across all 13 guides, linked from `README.ar.md`.

## [2.3.7] - 2026-12-13

### Added
- Added Bahasa Indonesia Vision-Language Model (VLM) VRAM guide [`VLM-VRAM-GUIDE.id.md`](./VLM-VRAM-GUIDE.id.md) covering 12 open-weight VLMs (4B–400B) at 8K/32K context, completing 100% Bahasa Indonesia parity across all 13 guides, linked from `README.id.md`.

## [2.3.6] - 2026-12-13

### Added
- Added Hindi small LLM (1B–14B) high-concurrency VRAM guide [`SMALL-LLM-HIGH-CONCURRENCY-GUIDE.hi.md`](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.hi.md) covering 10 models at concurrency=4 (FP16 vs FP8 KV), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `SMALL-LLM-HIGH-CONCURRENCY-GUIDE`, linked from `README.hi.md`.

## [2.3.5] - 2026-12-13

### Added
- Added Arabic small LLM (1B–14B) high-concurrency VRAM guide [`SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ar.md`](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ar.md) covering 10 models at concurrency=4 (FP16 vs FP8 KV), linked from `README.ar.md`.

## [2.3.4] - 2026-12-13

### Added
- Added Bahasa Indonesia small LLM (1B–14B) high-concurrency VRAM guide [`SMALL-LLM-HIGH-CONCURRENCY-GUIDE.id.md`](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.id.md) covering 10 models at concurrency=4 (FP16 vs FP8 KV), linked from `README.id.md`.

## [2.3.3] - 2026-12-13

### Added
- Added Hindi reasoning LLM VRAM guide [`REASONING-LLM-VRAM-GUIDE.hi.md`](./REASONING-LLM-VRAM-GUIDE.hi.md) covering 12 open-weight reasoning models (7B–671B) at 32K/128K context, completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `REASONING-LLM-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.3.2] - 2026-12-13

### Added
- Added Arabic reasoning LLM VRAM guide [`REASONING-LLM-VRAM-GUIDE.ar.md`](./REASONING-LLM-VRAM-GUIDE.ar.md) covering 12 open-weight reasoning models (7B–671B) at 32K/128K context, linked from `README.ar.md`.

## [2.3.1] - 2026-12-13

### Added
- Added Bahasa Indonesia reasoning LLM VRAM guide [`REASONING-LLM-VRAM-GUIDE.id.md`](./REASONING-LLM-VRAM-GUIDE.id.md) covering 12 open-weight reasoning models (7B–671B) at 32K/128K context, linked from `README.id.md`.

## [2.3.0] - 2026-12-13

### Added
- Added Hindi 128K long-context LLM VRAM guide [`LONG-CONTEXT-128K-VRAM-GUIDE.hi.md`](./LONG-CONTEXT-128K-VRAM-GUIDE.hi.md) covering 8K→128K VRAM jumps across 11 flagship models and single-GPU fit counts across all 100 models, completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `LONG-CONTEXT-128K-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.2.9] - 2026-12-13

### Added
- Added Arabic 128K long-context LLM VRAM guide [`LONG-CONTEXT-128K-VRAM-GUIDE.ar.md`](./LONG-CONTEXT-128K-VRAM-GUIDE.ar.md) covering 8K→128K VRAM jumps across 11 flagship models and single-GPU fit counts across all 100 models, linked from `README.ar.md`.

## [2.2.8] - 2026-12-13

### Added
- Added Bahasa Indonesia 128K long-context LLM VRAM guide [`LONG-CONTEXT-128K-VRAM-GUIDE.id.md`](./LONG-CONTEXT-128K-VRAM-GUIDE.id.md) covering 8K→128K VRAM jumps across 11 flagship models and single-GPU fit counts across all 100 models, linked from `README.id.md`.

## [2.2.7] - 2026-12-13

### Added
- Added Hindi coding LLM VRAM guide [`CODING-LLM-VRAM-GUIDE.hi.md`](./CODING-LLM-VRAM-GUIDE.hi.md) covering 10 open-weight coding models (7B–480B) at 8K/32K/128K context, completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `CODING-LLM-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.2.6] - 2026-12-13

### Added
- Added Arabic coding LLM VRAM guide [`CODING-LLM-VRAM-GUIDE.ar.md`](./CODING-LLM-VRAM-GUIDE.ar.md) covering 10 open-weight coding models (7B–480B) at 8K/32K/128K context, linked from `README.ar.md`.

## [2.2.5] - 2026-12-13

### Added
- Added Bahasa Indonesia coding LLM VRAM guide [`CODING-LLM-VRAM-GUIDE.id.md`](./CODING-LLM-VRAM-GUIDE.id.md) covering 10 open-weight coding models (7B–480B) at 8K/32K/128K context, linked from `README.id.md`.

## [2.2.4] - 2026-12-13

### Added
- Added Hindi single-GPU max context length & concurrency guide [`MAX-CONTEXT-BY-GPU.hi.md`](./MAX-CONTEXT-BY-GPU.hi.md) derived from `open_llm_vram_max_context_by_gpu.csv`, completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `MAX-CONTEXT-BY-GPU`, linked from `README.hi.md`.

## [2.2.3] - 2026-12-13

### Added
- Added Arabic single-GPU max context length & concurrency guide [`MAX-CONTEXT-BY-GPU.ar.md`](./MAX-CONTEXT-BY-GPU.ar.md) derived from `open_llm_vram_max_context_by_gpu.csv`, linked from `README.ar.md`.

## [2.2.2] - 2026-12-13

### Added
- Added Bahasa Indonesia single-GPU max context length & concurrency guide [`MAX-CONTEXT-BY-GPU.id.md`](./MAX-CONTEXT-BY-GPU.id.md) derived from `open_llm_vram_max_context_by_gpu.csv`, linked from `README.id.md`.

## [2.2.1] - 2026-12-13

### Added
- Added Hindi LoRA/QLoRA fine-tuning VRAM guide [`LORA-FINETUNING-VRAM-GUIDE.hi.md`](./LORA-FINETUNING-VRAM-GUIDE.hi.md) covering 8 flagship models (8B–72B), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `LORA-FINETUNING-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.2.0] - 2026-12-13

### Added
- Added Arabic LoRA/QLoRA fine-tuning VRAM guide [`LORA-FINETUNING-VRAM-GUIDE.ar.md`](./LORA-FINETUNING-VRAM-GUIDE.ar.md) covering 8 flagship models (8B–72B), linked from `README.ar.md`.

## [2.1.9] - 2026-12-13

### Added
- Added Bahasa Indonesia LoRA/QLoRA fine-tuning VRAM guide [`LORA-FINETUNING-VRAM-GUIDE.id.md`](./LORA-FINETUNING-VRAM-GUIDE.id.md) covering 8 flagship models (8B–72B), linked from `README.id.md`.

## [2.1.8] - 2026-12-13

### Added
- Added Hindi KV Cache & FP8 KV VRAM savings guide [`KV-CACHE-VRAM-GUIDE.hi.md`](./KV-CACHE-VRAM-GUIDE.hi.md), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `KV-CACHE-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.1.7] - 2026-12-13

### Added
- Added Arabic KV Cache & FP8 KV VRAM savings guide [`KV-CACHE-VRAM-GUIDE.ar.md`](./KV-CACHE-VRAM-GUIDE.ar.md) covering GQA vs MLA formulas and FP16/FP8 KV comparisons at concurrency=4, linked from `README.ar.md`.

## [2.1.6] - 2026-12-13

### Added
- Added Bahasa Indonesia KV Cache & FP8 KV VRAM savings guide [`KV-CACHE-VRAM-GUIDE.id.md`](./KV-CACHE-VRAM-GUIDE.id.md) covering GQA vs MLA formulas and FP16/FP8 KV comparisons at concurrency=4, linked from `README.id.md`.

## [2.1.5] - 2026-12-13

### Added
- Added Hindi vLLM / Ollama / SGLang VRAM sizing & OOM troubleshooting guide [`VLLM-OLLAMA-SGLANG-SIZING.hi.md`](./VLLM-OLLAMA-SGLANG-SIZING.hi.md), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `VLLM-OLLAMA-SGLANG-SIZING`, linked from `README.hi.md`.

## [2.1.4] - 2026-12-13

### Added
- Added Arabic vLLM / Ollama / SGLang VRAM sizing & OOM troubleshooting guide [`VLLM-OLLAMA-SGLANG-SIZING.ar.md`](./VLLM-OLLAMA-SGLANG-SIZING.ar.md), linked from `README.ar.md`.

## [2.1.3] - 2026-12-13

### Added
- Added Bahasa Indonesia vLLM / Ollama / SGLang VRAM sizing & OOM troubleshooting guide [`VLLM-OLLAMA-SGLANG-SIZING.id.md`](./VLLM-OLLAMA-SGLANG-SIZING.id.md), linked from `README.id.md`.

## [2.1.2] - 2026-12-13

### Added
- Added Hindi MoE VRAM guide [`MOE-VRAM-GUIDE.hi.md`](./MOE-VRAM-GUIDE.hi.md), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `MOE-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.1.1] - 2026-12-13

### Added
- Added Arabic MoE VRAM guide [`MOE-VRAM-GUIDE.ar.md`](./MOE-VRAM-GUIDE.ar.md) covering 12 flagship MoE models at 32K context and 3 localized Arabic Q&As, linked from `README.ar.md`.

## [2.1.0] - 2026-12-13

### Added
- Added Bahasa Indonesia MoE VRAM guide [`MOE-VRAM-GUIDE.id.md`](./MOE-VRAM-GUIDE.id.md) covering 12 flagship MoE models at 32K context and 3 localized Indonesian Q&As, linked from `README.id.md`.

## [2.0.9] - 2026-12-13

### Added
- Added Hindi quantization VRAM guide [`QUANTIZATION-VRAM-GUIDE.hi.md`](./QUANTIZATION-VRAM-GUIDE.hi.md), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `QUANTIZATION-VRAM-GUIDE`, linked from `README.hi.md`.

## [2.0.8] - 2026-12-13

### Added
- Added Arabic quantization VRAM guide [`QUANTIZATION-VRAM-GUIDE.ar.md`](./QUANTIZATION-VRAM-GUIDE.ar.md) covering FP16 vs INT8 vs INT4 fit counts across 100 models, 10 flagship model comparisons at 32K context, and 3 localized Arabic Q&As, linked from `README.ar.md`.

## [2.0.7] - 2026-12-13

### Added
- Added Bahasa Indonesia quantization VRAM guide [`QUANTIZATION-VRAM-GUIDE.id.md`](./QUANTIZATION-VRAM-GUIDE.id.md) covering FP16 vs INT8 vs INT4 fit counts across 100 models, 10 flagship model comparisons at 32K context, and 3 localized Indonesian Q&As, linked from `README.id.md`.

## [2.0.6] - 2026-12-13

### Added
- Added Hindi multi-GPU VRAM sizing guide [`MULTI-GPU-GUIDE.hi.md`](./MULTI-GPU-GUIDE.hi.md), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `MULTI-GPU-GUIDE`, linked from `README.hi.md`.

## [2.0.5] - 2026-12-13

### Added
- Added Arabic multi-GPU VRAM sizing guide [`MULTI-GPU-GUIDE.ar.md`](./MULTI-GPU-GUIDE.ar.md) covering 2×/4×/8× tensor-parallel configurations for flagship LLMs at 32K context and 3 localized Arabic Q&As, linked from `README.ar.md`.

## [2.0.4] - 2026-12-13

### Added
- Added Bahasa Indonesia multi-GPU VRAM sizing guide [`MULTI-GPU-GUIDE.id.md`](./MULTI-GPU-GUIDE.id.md) covering 2×/4×/8× tensor-parallel configurations for flagship LLMs at 32K context and 3 localized Indonesian Q&As, linked from `README.id.md`.

## [2.0.3] - 2026-12-13

### Added
- Added Hindi single-GPU tier selection guide [`GPU-TIER-SELECTION-GUIDE.hi.md`](./GPU-TIER-SELECTION-GUIDE.hi.md), completing 6-language coverage (EN/ZH/JA/ID/AR/HI) for `GPU-TIER-SELECTION-GUIDE`, linked from `README.hi.md`.

## [2.0.2] - 2026-12-13

### Added
- Added Arabic single-GPU tier selection guide [`GPU-TIER-SELECTION-GUIDE.ar.md`](./GPU-TIER-SELECTION-GUIDE.ar.md) covering 24–192 GB single-GPU fit counts across 100 models, 9 flagship models at 32K context, and 3 localized Arabic Q&As, linked from `README.ar.md`.

## [2.0.1] - 2026-12-13

### Added
- Added Bahasa Indonesia single-GPU tier selection guide [`GPU-TIER-SELECTION-GUIDE.id.md`](./GPU-TIER-SELECTION-GUIDE.id.md) covering 24–192 GB single-GPU fit counts across 100 models, 9 flagship models at 32K context, and 3 localized Indonesian Q&As, linked from `README.id.md`.

## [2.0.0] - 2026-12-13

### Changed
- Milestone release `v2.0.0`: 100% EN / Simplified Chinese / Japanese parity across all 13 direct-answer VRAM guides (39 guides total), paired with 6-language dataset cards and 2,800 reproducible rows across 5 structured tables.
- Updated repository root `README.md` and `CITATION.cff` to `v2.0.0`.

## [1.9.6] - 2026-12-13

### Added
- Added Japanese vLLM / Ollama / SGLang VRAM sizing & OOM troubleshooting guide [`VLLM-OLLAMA-SGLANG-SIZING.ja.md`](./VLLM-OLLAMA-SGLANG-SIZING.ja.md), completing 100% Japanese localization for all 13 direct-answer guides, linked from `README.ja.md`.

## [1.9.5] - 2026-12-13

### Added
- Added Simplified Chinese vLLM / Ollama / SGLang VRAM sizing & OOM troubleshooting guide [`VLLM-OLLAMA-SGLANG-SIZING.zh.md`](./VLLM-OLLAMA-SGLANG-SIZING.zh.md), completing 100% Simplified Chinese localization for all 13 direct-answer guides, linked from `README.zh.md`.

## [1.9.4] - 2026-12-13

### Added
- Added Japanese single-GPU max context & concurrency guide [`MAX-CONTEXT-BY-GPU.ja.md`](./MAX-CONTEXT-BY-GPU.ja.md) covering 24–192 GB single-GPU FP16/FP8 KV token budgets for flagship models and 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.9.3] - 2026-12-13

### Added
- Added Simplified Chinese single-GPU max context & concurrency guide [`MAX-CONTEXT-BY-GPU.zh.md`](./MAX-CONTEXT-BY-GPU.zh.md) covering 24–192 GB single-GPU FP16/FP8 KV token budgets for flagship models and 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.9.2] - 2026-12-13

### Added
- Added Japanese LoRA/QLoRA fine-tuning VRAM guide [`LORA-FINETUNING-VRAM-GUIDE.ja.md`](./LORA-FINETUNING-VRAM-GUIDE.ja.md) covering 8 flagship models (8B–72B) across QLoRA (4-bit) and LoRA (BF16) with 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.9.1] - 2026-12-13

### Added
- Added Simplified Chinese LoRA/QLoRA fine-tuning VRAM guide [`LORA-FINETUNING-VRAM-GUIDE.zh.md`](./LORA-FINETUNING-VRAM-GUIDE.zh.md) covering 8 flagship models (8B–72B) across QLoRA (4-bit) and LoRA (BF16) with 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.9.0] - 2026-12-13

### Added
- Added Japanese quantization VRAM guide [`QUANTIZATION-VRAM-GUIDE.ja.md`](./QUANTIZATION-VRAM-GUIDE.ja.md) covering FP16 vs INT8 vs INT4 fit counts across 100 models, 10 flagship model comparisons at 32K context, and 3 localized Japanese Q&As, linked from `README.ja.md`.

### Changed
- Updated `CITATION.cff` to `v1.9.0` (`2026-12-13`) with `repository-code` metadata.
- Updated repository root `README.md` to `v1.9.0` (13 English + 20 ZH/JA localized direct-answer guides).

## [1.8.9] - 2026-12-12

### Added
- Added Simplified Chinese quantization VRAM guide [`QUANTIZATION-VRAM-GUIDE.zh.md`](./QUANTIZATION-VRAM-GUIDE.zh.md) covering FP16 vs INT8 vs INT4 fit counts across 100 models, 10 flagship model comparisons at 32K context, and 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.8.8] - 2026-12-12

### Added
- Added Japanese MoE VRAM guide [`MOE-VRAM-GUIDE.ja.md`](./MOE-VRAM-GUIDE.ja.md) covering 12 flagship MoE models at 32K context with 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.8.7] - 2026-12-12

### Added
- Added Simplified Chinese MoE VRAM guide [`MOE-VRAM-GUIDE.zh.md`](./MOE-VRAM-GUIDE.zh.md) covering 12 flagship MoE models (Kimi K2 1T, DeepSeek-R1 671B, Llama 4 Maverick/Scout, GLM-4.5/Air, Qwen3-235B-A22B, Mixtral 8x22B/8x7B, GPT-OSS-120B/20B, Qwen3-30B-A3B) at 32K context with 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.8.6] - 2026-12-12

### Added
- Added Japanese small-LLM high-concurrency VRAM guide [`SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ja.md`](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.ja.md) covering 10 small models (1B–14B) at 32K and 128K context with concurrency=4 across FP16 and FP8 KV cache, linked from `README.ja.md`.

## [1.8.5] - 2026-12-12

### Added
- Added Simplified Chinese small-LLM high-concurrency VRAM guide [`SMALL-LLM-HIGH-CONCURRENCY-GUIDE.zh.md`](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.zh.md) covering 10 small models (1B–14B) at 32K and 128K context with concurrency=4 across FP16 and FP8 KV cache, linked from `README.zh.md`.

## [1.8.4] - 2026-12-12

### Added
- Added Japanese 128K long-context VRAM guide [`LONG-CONTEXT-128K-VRAM-GUIDE.ja.md`](./LONG-CONTEXT-128K-VRAM-GUIDE.ja.md) covering 128K single-GPU fit counts across 100 open-weight models, 8K→128K VRAM jumps for 11 flagship models, and 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.8.3] - 2026-12-12

### Added
- Added Simplified Chinese 128K long-context VRAM guide [`LONG-CONTEXT-128K-VRAM-GUIDE.zh.md`](./LONG-CONTEXT-128K-VRAM-GUIDE.zh.md) covering 128K single-GPU fit counts across 100 open-weight models, 8K→128K VRAM jumps for 11 flagship models, and 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.8.2] - 2026-12-12

### Added
- Added Japanese Vision-Language Model (VLM) VRAM guide [`VLM-VRAM-GUIDE.ja.md`](./VLM-VRAM-GUIDE.ja.md) covering 12 multimodal VLMs (Llama 4 Maverick/Scout, InternVL3 78B/8B, Qwen2.5-VL 72B/32B/7B, LLaVA 1.6 34B, Gemma 3 27B/12B/4B, Pixtral 12B) across 8K/32K context with 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.8.1] - 2026-12-12

### Added
- Added Simplified Chinese Vision-Language Model (VLM) VRAM guide [`VLM-VRAM-GUIDE.zh.md`](./VLM-VRAM-GUIDE.zh.md) covering 12 multimodal VLMs (Llama 4 Maverick/Scout, InternVL3 78B/8B, Qwen2.5-VL 72B/32B/7B, LLaVA 1.6 34B, Gemma 3 27B/12B/4B, Pixtral 12B) across 8K/32K context with 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.8.0] - 2026-12-12

### Added
- Added Japanese coding LLM VRAM guide [`CODING-LLM-VRAM-GUIDE.ja.md`](./CODING-LLM-VRAM-GUIDE.ja.md) covering 10 open-weight coding models (Qwen3-Coder-480B/30B, Qwen2.5-Coder-32B/14B/7B, Devstral Small 24B, Codestral 22B, CodeLlama 34B, StarCoder2 15B, DeepSeek Coder V2 Lite) across 8K/32K/128K context with 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.7.9] - 2026-12-12

### Added
- Added Simplified Chinese coding LLM VRAM guide [`CODING-LLM-VRAM-GUIDE.zh.md`](./CODING-LLM-VRAM-GUIDE.zh.md) covering 10 open-weight coding models (Qwen3-Coder-480B/30B, Qwen2.5-Coder-32B/14B/7B, Devstral Small 24B, Codestral 22B, CodeLlama 34B, StarCoder2 15B, DeepSeek Coder V2 Lite) across 8K/32K/128K context with 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.7.8] - 2026-12-12

### Added
- Added Japanese reasoning LLM VRAM guide [`REASONING-LLM-VRAM-GUIDE.ja.md`](./REASONING-LLM-VRAM-GUIDE.ja.md) covering 12 open-weight reasoning models (DeepSeek-R1/R1-0528, Qwen3-235B-A22B, GPT-OSS-120B/20B, DeepSeek-R1-Distill 70B/32B/14B/8B/7B, QwQ-32B, Qwen3-30B-A3B, Magistral Small 24B, Phi-4 Reasoning 14B) across 32K and 128K context with 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.7.7] - 2026-12-12

### Added
- Added Simplified Chinese reasoning LLM VRAM guide [`REASONING-LLM-VRAM-GUIDE.zh.md`](./REASONING-LLM-VRAM-GUIDE.zh.md) covering 12 open-weight reasoning models (DeepSeek-R1/R1-0528, Qwen3-235B-A22B, GPT-OSS-120B/20B, DeepSeek-R1-Distill 70B/32B/14B/8B/7B, QwQ-32B, Qwen3-30B-A3B, Magistral Small 24B, Phi-4 Reasoning 14B) across 32K and 128K context with 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.7.6] - 2026-12-12

### Added
- Added Japanese KV Cache & FP8 KV guide [`KV-CACHE-VRAM-GUIDE.ja.md`](./KV-CACHE-VRAM-GUIDE.ja.md) covering GQA (93 models) vs MLA (7 models) formulas, 32K/128K concurrency=4 FP16 vs FP8 KV comparisons across 10 flagship models, and 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.7.5] - 2026-12-12

### Added
- Added Simplified Chinese KV Cache & FP8 KV guide [`KV-CACHE-VRAM-GUIDE.zh.md`](./KV-CACHE-VRAM-GUIDE.zh.md) covering GQA (93 models) vs MLA (7 models) formulas, 32K/128K concurrency=4 FP16 vs FP8 KV comparisons across 10 flagship models, and 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.7.4] - 2026-12-12

### Added
- Added Japanese single-GPU tier selection guide [`GPU-TIER-SELECTION-GUIDE.ja.md`](./GPU-TIER-SELECTION-GUIDE.ja.md) covering 24/32/48/80/141/192 GB single-GPU fit counts across 100 open-weight models, 9 flagship 32K placement rows, and 3 localized Japanese Q&As, linked from `README.ja.md`.

## [1.7.3] - 2026-12-12

### Added
- Added Simplified Chinese single-GPU tier selection guide [`GPU-TIER-SELECTION-GUIDE.zh.md`](./GPU-TIER-SELECTION-GUIDE.zh.md) covering 24/32/48/80/141/192 GB single-GPU fit counts across 100 open-weight models, 9 flagship 32K placement rows, and 3 localized Chinese Q&As, linked from `README.zh.md`.

## [1.7.2] - 2026-12-12

### Added
- Added Japanese multi-GPU VRAM planning guide [`MULTI-GPU-GUIDE.ja.md`](./MULTI-GPU-GUIDE.ja.md) covering 2×/4×/8× tensor-parallel GPU counts for DeepSeek-R1 671B, Llama 3.1 405B, Qwen3-235B-A22B, GPT-OSS-120B, Llama 3.3 70B, and Qwen3-32B with localized Japanese Q&As, linked from `README.ja.md`.

## [1.7.1] - 2026-12-12

### Added
- Added Simplified Chinese multi-GPU VRAM planning guide [`MULTI-GPU-GUIDE.zh.md`](./MULTI-GPU-GUIDE.zh.md) covering 2×/4×/8× tensor-parallel GPU counts for DeepSeek-R1 671B, Llama 3.1 405B, Qwen3-235B-A22B, GPT-OSS-120B, Llama 3.3 70B, and Qwen3-32B with localized Chinese Q&As, linked from `README.zh.md`.

## [1.7.0] - 2026-12-12

### Added
- Added [`LONG-CONTEXT-128K-VRAM-GUIDE.md`](./LONG-CONTEXT-128K-VRAM-GUIDE.md) summarizing 128K single-GPU fit counts across all 100 open-weight models (24/32/48/80/141/192 GB), 8K→128K VRAM jumps for 11 flagship models, and 3 direct long-context Q&As, cross-linked from `README.md`.

## [1.6.9] - 2026-12-12

### Changed
- Updated repository root `README.md`, Simplified Chinese `README.zh.md`, and Japanese `README.ja.md` navigation links to index all 12 direct-answer VRAM guides (`MULTI-GPU`, `VLLM-OLLAMA-SGLANG`, `QUANTIZATION`, `MAX-CONTEXT-BY-GPU`, `MOE`, `LORA-FINETUNING`, `KV-CACHE`, `GPU-TIER-SELECTION`, `VLM`, `CODING-LLM`, `REASONING-LLM`, and `SMALL-LLM-HIGH-CONCURRENCY`).

## [1.6.8] - 2026-12-12

### Added
- Added [`SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md`](./SMALL-LLM-HIGH-CONCURRENCY-GUIDE.md) comparing 10 small open-weight LLMs (1B–14B: Qwen3-14B, Phi-4 Reasoning, Gemma 3 12B/4B/1B, Qwen3-8B/4B, Llama 3.1 8B, Qwen 2.5 7B, Llama 3.2 3B) at 32K and 128K context with concurrency=4 across FP16 KV and FP8 KV from `open_llm_vram_concurrency_fp8kv.csv`, cross-linked from `README.md`.

## [1.6.7] - 2026-12-12

### Added
- Added [`REASONING-LLM-VRAM-GUIDE.md`](./REASONING-LLM-VRAM-GUIDE.md) covering 12 open-weight reasoning models from the 100-model dataset (DeepSeek-R1 / R1-0528, Qwen3-235B-A22B, GPT-OSS-120B/20B, DeepSeek-R1-Distill 70B/32B/14B/8B/7B, QwQ-32B, Qwen3-30B-A3B, Magistral Small 24B, Phi-4 Reasoning 14B) across 32K and 128K long-chain-of-thought context lengths with 3 direct Q&As, cross-linked from `README.md`.

## [1.6.6] - 2026-12-12

### Added
- Added [`CODING-LLM-VRAM-GUIDE.md`](./CODING-LLM-VRAM-GUIDE.md) covering 10 open-weight coding LLMs from the 100-model dataset (Qwen3-Coder-480B-A35B, Qwen3-Coder-30B-A3B, Qwen2.5-Coder-32B/14B/7B, Devstral Small 24B, Codestral 22B, CodeLlama 34B, StarCoder2 15B, DeepSeek Coder V2 Lite) across 8K/32K/128K context and INT4/INT8/FP16 precisions with 3 direct Q&As, cross-linked from `README.md`.

## [1.6.5] - 2026-12-12

### Added
- Added [`VLM-VRAM-GUIDE.md`](./VLM-VRAM-GUIDE.md) covering 12 multimodal Vision-Language Models from the 100-model dataset (Llama 4 Maverick/Scout, InternVL3 78B/8B, Qwen2.5-VL 72B/32B/7B, LLaVA 1.6 34B, Gemma 3 27B/12B/4B, Pixtral 12B) across 8K/32K context and INT4/INT8/FP16 precisions with 3 direct Q&As, cross-linked from `README.md`.

## [1.6.4] - 2026-12-12

### Added
- Added [`GPU-TIER-SELECTION-GUIDE.md`](./GPU-TIER-SELECTION-GUIDE.md) summarizing exact model fit counts (out of 100 open-weight LLMs at 8K and 32K context across INT4/INT8/FP16) for 24 GB (RTX 4090/3090), 32 GB (RTX 5090), 48 GB (L40S/RTX 4090 48GB), 80 GB (A100/H100), 141 GB (H200), and 192 GB (B200) single-GPU tiers, with flagship placement tables and 3 direct selection Q&As, cross-linked from `README.md`.

## [1.6.3] - 2026-12-12

### Added
- Added [`KV-CACHE-VRAM-GUIDE.md`](./KV-CACHE-VRAM-GUIDE.md) explaining GQA (93 models) vs MLA (7 models) KV cache formulas and comparing 32K/128K concurrency=4 FP16 KV vs FP8 KV savings across 10 flagship open-weight models from `open_llm_vram_concurrency_fp8kv.csv`, cross-linked from `README.md`.
- Added `--max-context` CLI usage example to `README.md` under Quick Query Examples.

## [1.6.2] - 2026-12-12

### Added
- Added [`LORA-FINETUNING-VRAM-GUIDE.md`](./LORA-FINETUNING-VRAM-GUIDE.md) comparing inference base weights from the v1.6.x dataset against QLoRA (4-bit NF4) and BF16 LoRA fine-tuning GPU sizing across 8 popular open-weight models (Llama 3.1 8B, Qwen3-8B, Qwen3-14B, Mistral Small 3.1 24B, Gemma 3 27B, Qwen3-32B, Llama 3.3 70B, and Qwen2.5-72B), cross-linked from `README.md`.

## [1.6.1] - 2026-12-12

### Added
- Added [`MOE-VRAM-GUIDE.md`](./MOE-VRAM-GUIDE.md) covering Mixture-of-Experts (MoE) VRAM requirements and the active-parameters myth across 12 flagship MoE models (Kimi K2 1T, DeepSeek-R1 671B, Llama 4 Maverick, GLM-4.5, Qwen3-235B-A22B, Mixtral 8x22B, GPT-OSS-120B, Llama 4 Scout, GLM-4.5-Air, Mixtral 8x7B, Qwen3-30B-A3B, and gpt-oss-20b), cross-linked from `README.md`.
- Updated [`query_examples.py`](./query_examples.py) with a `--max-context` CLI flag to inspect single-GPU FP16/FP8 KV maximum context capacity from `open_llm_vram_max_context_by_gpu.csv`.

## [1.6.0] - 2026-12-12

### Added
- Added single-GPU maximum context & concurrency capacity matrix (`open_llm_vram_max_context_by_gpu.csv`, `open_llm_vram_max_context_by_gpu.jsonl`, and `open_llm_vram_max_context_by_gpu.parquet`, **300 rows**: 100 models × 3 precisions) computing exact maximum KV cache tokens at FP16 KV and FP8 KV on 24 GB (RTX 4090), 32 GB (RTX 5090), 48 GB (L40S), 80 GB (H100 / A100), 141 GB (H200), and 192 GB (B200) GPUs using `vram_calc.py`.
- Added [`MAX-CONTEXT-BY-GPU.md`](./MAX-CONTEXT-BY-GPU.md) with a flagship single-GPU max-context table and direct Q&A for Llama 3.3 70B, Qwen3-32B, Gemma 3 27B, Mistral Small 3.1 24B, and gpt-oss-120b, cross-linked from `README.md` and the repository root `README.md`.

## [1.5.0] - 2026-12-11

### Added
- Added multi-GPU tensor parallelism sizing matrix (`open_llm_vram_multi_gpu.csv`, `open_llm_vram_multi_gpu.jsonl`, and `open_llm_vram_multi_gpu.parquet`, **300 rows**: 100 models × 3 precisions at 32K context, concurrency=1) mapping each model to minimum GPU counts (`1`, `2`, `4`, `8`, `>8`) across RTX 4090 (24 GB), RTX 5090 (32 GB), L40S (48 GB), H100 (80 GB), H200 (141 GB), and B200 (192 GB).
- Added [`MULTI-GPU-GUIDE.md`](./MULTI-GPU-GUIDE.md) with a flagship multi-GPU VRAM matrix and direct answers for DeepSeek-R1 671B, Llama 3.3 70B, Llama 3.1 405B, Qwen3-235B-A22B, and gpt-oss-120b, linked from `README.md`.

## [1.4.1] - 2026-12-11

### Added
- Added [`query_examples.py`](./query_examples.py), a zero-dependency-fallback DuckDB / Python CLI script that queries `open_llm_vram_dataset.parquet` and `open_llm_vram_concurrency_fp8kv.parquet` to list the largest open-weight LLMs fitting a given GPU VRAM budget (24 GB / 48 GB / 80 GB), rank 128K concurrency=4 FP8 KV cache savings, and print per-model VRAM breakdowns.
- Added a **Quick Query Examples (DuckDB & Python)** section and updated the file list in `README.md`.

## [1.4.0] - 2026-12-11

### Added
- Added `model_architecture_index.csv`, `model_architecture_index.jsonl`, and `model_architecture_index.parquet` (**100 rows**, one per open-weight LLM) with Hugging Face repository IDs, official `config.json` source URLs, parameter counts, KV cache architecture (`gqa` / `mha` / `mla`), layer counts, and head dimensions, generated directly by `generate_dataset.py`.
- Added Japanese dataset card and direct-answer FAQ (`README.ja.md`) covering DeepSeek-R1, Llama 3.1/3.3 70B, Qwen3-32B, 24GB/48GB/80GB GPU tiers, and 128K concurrency=4 FP16 vs FP8 KV cache comparisons, cross-linked from `README.md` and `README.zh.md`.

## [1.3.0] - 2026-12-11

### Added
- Added Apache Parquet exports (`open_llm_vram_dataset.parquet` and `open_llm_vram_concurrency_fp8kv.parquet`) for direct analytics with DuckDB, Polars, and Hugging Face Datasets.
- Added Simplified Chinese dataset card and direct-answer FAQ (`README.zh.md`) covering DeepSeek-R1, Llama 3.1/3.3 70B, Qwen3-32B, 24GB/48GB/80GB GPU tiers, and 128K concurrency=4 FP16 vs FP8 KV cache comparisons, linked from `README.md`.

## [1.2.0] - 2026-12-11

### Added
- Added concurrency & FP8 KV cache comparison tables (`open_llm_vram_concurrency_fp8kv.csv` and `open_llm_vram_concurrency_fp8kv.jsonl`, **1,200 rows**: 100 models × 3 precisions × 2 long contexts [32K, 128K] × 2 KV cache precisions [FP16, FP8] at `concurrency=4`).
- Updated `README.md` with a **128K Context & Concurrency=4 (FP16 KV vs FP8 KV)** comparison table and a **24 GB / 48 GB / 80 GB GPU Tier Fit** quick-reference guide linking to dedicated `/vram/<slug>` and `/rent-*` pages.

## [1.1.0] - 2026-12-11

### Added
- Added **128K context (`131072` tokens)** rows for all 100 open-weight LLMs across 3 precisions, expanding the dataset from 600 rows to **900 rows** (`open_llm_vram_dataset.csv` and `open_llm_vram_dataset.jsonl`).
- Added reproducible generator script [`generate_dataset.py`](./generate_dataset.py), which imports `load_models` and `estimate_vram` directly from `../hf-vram-calculator-space/vram_calc.py` to guarantee identical numbers across the dataset, Hugging Face Space, and [cloudgpu.app/gpu-vram-calculator](https://cloudgpu.app/gpu-vram-calculator).

## [1.0.0] - 2026-12-11

### Added
- Initial public release covering **100 open-weight LLMs** × 3 weight precisions (`FP16/BF16`, `FP8/INT8`, `INT4/Q4`) × 2 context lengths (`8K`, `32K`) = **600 rows** in CSV (`open_llm_vram_dataset.csv`) and JSONL (`open_llm_vram_dataset.jsonl`).
- Reproducible VRAM estimation methodology aligned with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator) and Hugging Face Space (`cloudgpuapp/gpu-vram-calculator`):
  - Weights = `params_b * bits_per_param / 8`
  - KV Cache = GQA/MHA/MLA architecture-specific formula from official Hugging Face `config.json`
  - Runtime Overhead = `1.0 GB + 5% * Weights`
- Dataset card (`README.md`) with quick-reference table, direct-answer FAQ, schema documentation, and BibTeX citation (`CITATION.cff`).
