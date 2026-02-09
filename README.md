# MLC-LLM REST API Serving

> Deploy compiled MLC-LLM models as OpenAI-compatible REST API servers with streaming, continuous batching, and speculative decoding.

## Overview

### What is this?

This workflow deploys a large language model (LLM) as a local or production REST API server. The server speaks the same protocol as OpenAI's API, so any tool or library that works with OpenAI (the official SDK, LangChain, LlamaIndex, curl) can talk to your locally-running model with zero code changes.

### Why use this?

Running LLMs through a REST API decouples the model from the application. Instead of embedding inference logic directly in your app, you start a server once and connect any number of clients to it. This gives you:

- **Drop-in OpenAI compatibility** -- switch between OpenAI and a local model by changing one URL
- **Streaming responses** via Server-Sent Events for real-time token delivery
- **Continuous batching** to handle multiple concurrent requests efficiently
- **GPU-optimized inference** through MLC-LLM's TVM compilation backend
- **Advanced acceleration** with speculative decoding, prefix caching, and tensor parallelism

### When to use this?

Use this workflow when you need to serve an LLM over HTTP -- whether for local development, internal tooling, or production deployment.

**Example use cases:**

- Serve a quantized Llama 3 model behind your web application
- Run a local OpenAI-compatible endpoint for development without API costs
- Deploy multi-GPU inference for high-throughput production workloads
- Integrate LLM capabilities into existing microservice architectures

---

## Quick Start

### Prerequisites

- Python 3.10+
- A CUDA-capable GPU (NVIDIA), Apple Silicon Mac (Metal), or Vulkan-capable GPU
- ~8 GB VRAM for a 7-8B parameter model with 4-bit quantization

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlc-ai-mlc-llm-rest-api-serving.git
cd workflow-mlc-ai-mlc-llm-rest-api-serving
pip install -r requirements.txt
```

### Basic Usage

```bash
# Start the server with a pre-quantized model from HuggingFace
python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"

# The server will:
#   1. Download the model (first time only)
#   2. JIT-compile the model library (first time only)
#   3. Start serving on http://127.0.0.1:8000

# Test with curl:
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "max_tokens": 256
  }'
```

---

## Project Structure

```
workflow-mlc-ai-mlc-llm-rest-api-serving/
├── README.md
├── requirements.txt
├── Dockerfile
├── config/
│   └── serving_config.yaml        # Default YAML configuration
├── src/
│   ├── __init__.py
│   ├── server/
│   │   ├── __init__.py
│   │   ├── launcher.py            # Server startup orchestration
│   │   └── health.py              # Health check utilities
│   ├── api/
│   │   ├── __init__.py
│   │   └── endpoints.py           # API endpoint reference
│   ├── engine/
│   │   ├── __init__.py
│   │   └── config.py              # ServerConfig dataclass + YAML loader
│   └── models/
│       ├── __init__.py
│       └── artifact_manager.py    # Model download and validation
├── scripts/
│   ├── serve.py                   # Main entry point: launch the server
│   └── health_check.py            # Check if server is running
├── examples/
│   ├── python/
│   │   ├── chat_completion.py     # OpenAI SDK chat example
│   │   ├── text_completion.py     # OpenAI SDK completion example
│   │   └── raw_http_client.py     # Raw HTTP requests example
│   └── curl/
│       └── chat_completion.sh     # curl examples for all endpoints
├── tests/
│   ├── __init__.py
│   ├── test_config.py             # Configuration loading tests
│   └── test_artifact_manager.py   # Artifact validation tests
└── .gitignore
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the server lifecycle: configuration (`src/engine/`), model preparation (`src/models/`), server setup (`src/server/`), and API surface (`src/api/`). Entry points in `scripts/` keep the CLI separate from library code. Examples show multiple client integration patterns.

---

## Configuration

The server can be configured via a YAML file, CLI arguments, or both (CLI overrides YAML).

### Using YAML Configuration

```bash
python scripts/serve.py --config config/serving_config.yaml
```

Edit `config/serving_config.yaml` to customize all settings. See the file for inline documentation of every parameter.

### Using CLI Arguments

```bash
# Production deployment with custom settings
python scripts/serve.py \
  --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \
  --mode server \
  --host 0.0.0.0 \
  --port 8080 \
  --gpu-memory-utilization 0.9
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Model path or `HF://` URL | (required) |
| `--device` | Target device (`auto`, `cuda`, `metal`, `vulkan`) | `auto` |
| `--mode` | Engine mode (`local`, `interactive`, `server`) | `local` |
| `--host` | Bind address | `127.0.0.1` |
| `--port` | Bind port | `8000` |
| `--gpu-memory-utilization` | GPU memory fraction (0.0 - 1.0) | `0.85` |
| `--tensor-parallel-shards` | Number of GPUs for tensor parallelism | `1` |
| `--speculative-mode` | Speculative decoding (`disable`, `small_draft`, `eagle`, `medusa`) | `disable` |
| `--prefix-cache-mode` | Prefix caching (`disable`, `radix`) | `radix` |
| `--enable-debug` | Enable debug endpoints | `false` |

### Engine Modes

| Mode | Max Batch Size | Memory Usage | Use Case |
|------|---------------|--------------|----------|
| `local` | 4 | Conservative | Development, local testing |
| `interactive` | 1 | Minimal | Single-user, lowest latency |
| `server` | Auto (maximized) | Aggressive | Production, multi-user |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Model Artifacts

Models can come from two sources:

```bash
# Option A: Pre-quantized from HuggingFace (recommended for getting started)
python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"

# Option B: Locally compiled model (faster startup, no JIT needed)
python scripts/serve.py --model ./dist/Llama-3-8B-q4f16_1 --model-lib ./dist/lib.so
```

#### 2. Launch the Server

```bash
# Development
python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"

# Production
python scripts/serve.py \
  --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \
  --mode server \
  --host 0.0.0.0 \
  --port 8000
```

#### 3. Verify the Server

```bash
# Health check
python scripts/health_check.py

# Or with curl
curl http://localhost:8000/v1/models
```

#### 4. Send Requests

```bash
# Using the OpenAI Python SDK
python examples/python/chat_completion.py

# Using curl
bash examples/curl/chat_completion.sh

# Using raw HTTP
python examples/python/raw_http_client.py
```

### Advanced Options

#### Multi-GPU Tensor Parallelism

```bash
python scripts/serve.py \
  --model "HF://mlc-ai/Llama-3-70B-Instruct-q4f16_1-MLC" \
  --tensor-parallel-shards 4 \
  --mode server
```

#### Speculative Decoding

```bash
# Small draft model (requires compatible draft model)
python scripts/serve.py \
  --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \
  --speculative-mode small_draft \
  --spec-draft-length 4

# Eagle-style speculative decoding
python scripts/serve.py \
  --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \
  --speculative-mode eagle
```

#### Docker Deployment

```bash
# Build
docker build -t mlc-llm-server .

# Run with GPU access
docker run --gpus all -p 8000:8000 \
  -e MODEL="HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \
  mlc-llm-server
```

#### Using with OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | Chat completion (OpenAI-compatible) |
| `/v1/completions` | POST | Text completion (OpenAI-compatible) |
| `/v1/models` | GET | List served models |
| `/metrics` | GET | Prometheus metrics |
| `/debug/*` | POST | Debug endpoints (when `--enable-debug`) |

---

## Development

### Running Tests

```bash
pip install pytest pyyaml
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all public functions.

---

## References

- [MLC-LLM GitHub Repository](https://github.com/mlc-ai/mlc-llm)
- [MLC-LLM Documentation](https://llm.mlc.ai/docs)
- [REST API Deployment Guide](https://llm.mlc.ai/docs/deploy/rest.html)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)

---

## License

This project follows the licensing terms of [MLC-LLM](https://github.com/mlc-ai/mlc-llm) (Apache 2.0).
