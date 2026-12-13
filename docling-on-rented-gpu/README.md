# Running Docling (GPU-Accelerated PDF & OCR Parsing) on a Rented Cloud GPU

Parse PDFs, tables, formulas, and scanned documents into clean Markdown/JSON with **Docling** on a rented GPU instance on [CloudGPU](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — with SSH access, CUDA pre-installed, and per-minute billing (1-minute minimum, stops when destroyed — see [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples)).

## 1. Pick a GPU

Docling combines layout detection, table structure recognition, and optional OCR/VLM backends. A single 16–24 GB GPU handles large batch PDF ingestion smoothly:

| Pipeline Mode | Approx. VRAM | Suggested GPU VRAM |
| :--- | :--- | :--- |
| Standard layout + TableFormer + OCR | ~4–6 GB | 8–16 GB+ |
| Batch multi-document parsing / VLM pipeline | ~12–20 GB | 24 GB |

Check current GPU availability on [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples).

## 2. Install Docling

SSH into your CloudGPU instance and create an isolated environment:

```bash
python3 -m venv ~/docling-env
source ~/docling-env/bin/activate
pip install --upgrade pip
pip install docling
```

Verify CUDA visibility:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Convert PDFs to Markdown on GPU

Save the following as `parse_docs.py`:

```python
import sys
from pathlib import Path
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

input_dir = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)

pipeline_options = PdfPipelineOptions()
pipeline_options.accelerator_options = AcceleratorOptions(
    num_threads=4,
    device=AcceleratorDevice.CUDA,
)

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)

for pdf in sorted(input_dir.glob("*.pdf")):
    result = converter.convert(pdf)
    out_file = output_dir / f"{pdf.stem}.md"
    out_file.write_text(result.document.export_to_markdown(), encoding="utf-8")
    print(f"Converted {pdf.name} -> {out_file.name}")
```

Run it on a folder of PDFs:

```bash
python3 parse_docs.py ./pdfs ./markdown_out
```

## 4. Clean Up When Done

Copy your parsed Markdown/JSON outputs back (`scp -r root@<instance-ip>:~/markdown_out ./`) and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops as soon as the instance is destroyed.
