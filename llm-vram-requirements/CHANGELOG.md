# Changelog

All notable changes to the **CloudGPU Open-Weight LLM VRAM Requirements Dataset** are documented in this file.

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
