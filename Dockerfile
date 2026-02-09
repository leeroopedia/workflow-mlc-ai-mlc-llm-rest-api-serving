# MLC-LLM REST API Server
# Multi-stage Dockerfile for containerized model serving
#
# Build:
#   docker build -t mlc-llm-server .
#
# Run:
#   docker run --gpus all -p 8000:8000 \
#     -e MODEL="HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \
#     mlc-llm-server

FROM python:3.11-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends git git-lfs && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Default environment variables
ENV MODEL="HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
ENV DEVICE="auto"
ENV MODE="server"
ENV HOST="0.0.0.0"
ENV PORT="8000"

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python scripts/health_check.py --host 127.0.0.1 --port ${PORT} || exit 1

ENTRYPOINT ["python", "scripts/serve.py"]
CMD ["--model", "${MODEL}", "--device", "${DEVICE}", "--mode", "${MODE}", "--host", "${HOST}", "--port", "${PORT}"]
