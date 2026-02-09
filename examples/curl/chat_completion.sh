#!/usr/bin/env bash
# MLC-LLM REST API - curl examples
#
# Prerequisites:
#   Start the server: python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
#
# Usage:
#   bash examples/curl/chat_completion.sh
#   SERVER_URL=http://remote-host:8080 bash examples/curl/chat_completion.sh

SERVER_URL="${SERVER_URL:-http://localhost:8000}"

echo "=============================================="
echo "MLC-LLM REST API - curl Examples"
echo "Server: ${SERVER_URL}"
echo "=============================================="
echo

# --- List Models ---
echo ">>> GET /v1/models"
curl -s "${SERVER_URL}/v1/models" | python3 -m json.tool
echo

# --- Chat Completion (Non-Streaming) ---
echo ">>> POST /v1/chat/completions (non-streaming)"
curl -s "${SERVER_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is MLC-LLM?"}
    ],
    "temperature": 0.7,
    "max_tokens": 256,
    "stream": false
  }' | python3 -m json.tool
echo

# --- Chat Completion (Streaming) ---
echo ">>> POST /v1/chat/completions (streaming)"
curl -sN "${SERVER_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "Write a short poem about code."}
    ],
    "temperature": 0.9,
    "max_tokens": 128,
    "stream": true
  }'
echo
echo

# --- Text Completion ---
echo ">>> POST /v1/completions"
curl -s "${SERVER_URL}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The future of machine learning is",
    "temperature": 0.7,
    "max_tokens": 100,
    "stream": false
  }' | python3 -m json.tool
echo
