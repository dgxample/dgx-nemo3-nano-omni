# dgx-nemo3-nano-omni

A self-hosted Docker setup for running **Nemotron-3-Nano-Omni** locally on a DGX Spark, served via [vLLM](https://github.com/vllm-project/vllm) with an OpenAI-compatible API and a built-in web UI.

Nemotron-3-Nano-Omni is a multimodal model — it handles text, images, audio, video, and document inputs in a single model.

Part of the [DGXample](https://github.com/dgxample) project — see the organization page or the included DGXAMPLE.md for run modes, strict network lockdown, security checks, resource limits, and HTTPS setup.

## Requirements

- **NVIDIA DGX Spark** (GB10, unified LPDDR5X memory). Other NVIDIA hardware may work but is untested.
- **Docker** with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- **sudo** — OPTIONAL but required for strict mode (iptables outbound blocking)
- **Python 3** — OPTIONAL but required on the host if you want to run the included test scripts

## Setup

```bash
git clone https://github.com/dgxample/dgx-nemo3-nano-omni
cd dgx-nemo3-nano-omni
./setup
```

The setup script prompts for:

| Setting | Description |
|---|---|
| Container UID | UID the container process runs as (defaults to your current user — model files downloaded to the host are owned by this UID) |
| Host port | Port to expose the API/UI on (default: 5000) |
| Model variant | `NVFP4` (21 GB, fastest), `FP8` (33 GB), or `BF16` (62 GB, full precision) |
| Model directory | Path to a directory on the host where models will be stored |
| Outbound lockdown | Defaults to strict mode and configures `docker-lockdown` |
| HTTPS | Whether to enable TLS (default: no — see [TLS / HTTPS](#tls--https)) |
| Restart policy | Whether the container auto-restarts on crash or reboot (default: no) |

Settings are saved to `.env`.

If the chosen model variant is not found in the model directory when you run `./start-container`, it will offer to download it from Hugging Face automatically. The download runs in a temporary container with the model directory mounted read-write; the main serving container mounts models read-only.

## Starting and stopping

```bash
./start-container           # use this normally - uses the settings in .env from running setup
./start-container --open    # override a strict setting to run in open mode — no outbound restrictions, no sudo needed
./start-container --build   # force a rebuild (required after Dockerfile changes)
./start-container --working # roll back to the :working image (saved before the last --build)
./stop-container
```

The container is healthy when the model has finished loading, which takes roughly:
- ~2 min to load weights (smallest model, on local storage)
- ~1 min for encoder warmup (if cached)
- ~15 min for encoder warmup + KV cache profiling (first run, or if `NUM_GPU_BLOCKS=0`)

Expect 15+ minutes startup on first run, or when running after a rebuild. Stop it and start again without rebuilding and it should start in ~3 minutes.

## Usage

### Web UI

Open `http://<dgx-ip-or-hostname>:<port>` (defaults to http, <port> defaults to 5000, but you may set it in setup).

### API

The server exposes an OpenAI-compatible API at `http://<dgx-ip-or-hostname>:<port>/v1/`. You can use any OpenAI-compatible client (e.g. Open WebUI) pointed at that base URL with model name `nemo3-nano-omni`.

### Test scripts

The `tests/` directory has standalone Python scripts (no dependencies beyond stdlib) for each input type:

```bash
# Text
python tests/test1-text.py "Explain how transformers work."

# Image
python tests/test2-image.py "Describe this image." photo.jpg

# Document (plain text or PDF)
python tests/test3-document.py "Summarize this." report.pdf

# Audio
python tests/test4-audio.py "Transcribe this." speech.wav

# Video
python tests/test5-video.py "Describe what happens." clip.mp4
```

All scripts accept `--url` or the `NEMOTRON_API` environment variable to point at a remote host:

```bash
NEMOTRON_API=http://<your-server-ip>:<port> python tests/test1-text.py "Hello"
```

Pass `-v` to any script for verbose output including token counts.

## Configuration

Settings in `docker-compose.yml` — defaults work for most setups:

| Variable | Default | Description |
|---|---|---|
| `MODEL_VARIANT` | from `.env` | Which model variant to load (`NVFP4` or `FP8`) — set by `./setup` |
| `MAX_MODEL_LEN` | `65536` | Maximum context length in tokens |
| `NUM_GPU_BLOCKS` | `1024` | KV cache block count; set to 0 to let vLLM profile and choose |
| `TENSOR_PARALLEL_SIZE` | `1` | Number of GPUs for tensor parallelism |

On DGX Spark, `GPU_MEMORY_UTILIZATION` has no effect (unified memory). Use `NUM_GPU_BLOCKS` to control KV cache size instead. Each block is ~6.24 MB; 1024 blocks ≈ 6.4 GB of context cache.

## TLS / HTTPS

HTTP: DEFAULT so both API and WebUI are easy to set up and use from any client. Unencrypted but often acceptable on a home network or with other encryption (e.g. with a separate VPN).

HTTPS Self-signed: OPTIONAL, understand that every browser, script, LLM interface, and agent would need to be set to accept insecure TLS or trust the certificate.

HTTPS CA-signed: OPTIONAL, encryption + ease of use, but advanced setup, e.g. from Let's Encrypt via DNS-01 challenge. Place `cert.pem` and `key.pem` in a cert directory and set `HOST_CERT_DIR` in `.env` and clients should automatically trust it.
