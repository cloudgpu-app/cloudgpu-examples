# Run Ollama + Open WebUI on a Rented GPU

*Maintained by the CloudGPU team — we're the CloudGPU team.*

Pairing **Ollama** with **Open WebUI** gives you a private, browser-based chat interface with document RAG, web search, and model switching backed by a rented GPU. This guide sets up both on a single instance and accesses the UI securely over an SSH tunnel.

---

## 1. GPU & VRAM Requirements

| Ollama Model Tag | Quantization | Suggested GPU |
| :--- | :---: | :--- |
| `qwen2.5:14b` / `llama3.1:8b` | Q4_K_M | Single 24 GB GPU (e.g., RTX 4090) |
| `qwen2.5:32b` / `deepseek-r1:32b` | Q4_K_M | Single 24 GB (tight context) or 48 GB (L40S) GPU |
| `llama3.3:70b` / `qwen2.5:72b` | Q4_K_M | Single 48 GB (L40S) or 80 GB (H100) GPU |

Check live GPU availability and current rates on [CloudGPU Pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=devrel&utm_campaign=examples) or launch directly from [CloudGPU Deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) (per-minute billing, 1-minute minimum, stops when destroyed — see `/pricing`).

---

## 2. Install and Start Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
OLLAMA_HOST=127.0.0.1:11434 nohup ollama serve > ollama.log 2>&1 &
```

Pull a model:

```bash
ollama pull qwen2.5:14b
```

---

## 3. Install and Start Open WebUI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install open-webui
```

Launch Open WebUI bound to localhost and pointed at Ollama:

```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434 \
WEBUI_AUTH=True \
open-webui serve --host 127.0.0.1 --port 8080
```

---

## 4. Access Securely via SSH Tunnel

From your local machine, forward port `8080`:

```bash
ssh -N -L 8080:127.0.0.1:8080 root@<your-instance-host> -p <ssh-port>
```

Then open `http://localhost:8080` in your local browser, create your local admin account, and select `qwen2.5:14b` from the model dropdown.

---

## 5. Quick Troubleshooting

- **Model list is empty in Open WebUI**: Verify Ollama is running (`curl http://127.0.0.1:11434/api/tags`) and `OLLAMA_BASE_URL` matches `http://127.0.0.1:11434`.
- **Context length truncated**: Increase context per model in Open WebUI under **Controls → Advanced Params → num_ctx** (e.g., `8192` or `16384`).

---

## Clean Up

When your session finishes, export any chats you want to keep and destroy the instance in the [CloudGPU Console](https://cloudgpu.app/deploy?utm_source=github&utm_medium=devrel&utm_campaign=examples) — billing is per-minute (1-minute minimum) and stops when destroyed.
