#!/usr/bin/env python3
"""Example: Direct HTTP requests using the requests library.

Demonstrates how to interact with the MLC-LLM server using raw HTTP
requests without the OpenAI SDK. Useful for understanding the wire
protocol or integrating with non-Python clients.

Prerequisites:
    1. Start the server:  python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
    2. Install requests:  pip install requests

Usage:
    python examples/python/raw_http_client.py
"""

import argparse
import json

import requests


def list_models(base_url: str) -> None:
    """List all served models."""
    print("=" * 50)
    print("List Models")
    print("=" * 50)

    response = requests.get(f"{base_url}/v1/models")
    data = response.json()

    print(f"Status: {response.status_code}")
    for model in data.get("data", []):
        print(f"  Model: {model['id']}")
    print()


def chat_completion_no_stream(base_url: str) -> None:
    """Send a non-streaming chat completion request."""
    print("=" * 50)
    print("Chat Completion (Non-Streaming)")
    print("=" * 50)

    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain REST APIs in one sentence."},
        ],
        "temperature": 0.7,
        "max_tokens": 100,
        "stream": False,
    }

    response = requests.post(
        f"{base_url}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
    )

    data = response.json()
    print(f"Response: {data['choices'][0]['message']['content']}")
    print(f"Usage: {json.dumps(data.get('usage', {}), indent=2)}")
    print()


def chat_completion_stream(base_url: str) -> None:
    """Send a streaming chat completion request via Server-Sent Events."""
    print("=" * 50)
    print("Chat Completion (Streaming SSE)")
    print("=" * 50)

    payload = {
        "messages": [
            {"role": "user", "content": "Count from 1 to 5."},
        ],
        "temperature": 0.3,
        "max_tokens": 100,
        "stream": True,
    }

    response = requests.post(
        f"{base_url}/v1/chat/completions",
        json=payload,
        headers={"Content-Type": "application/json"},
        stream=True,
    )

    print("Response: ", end="", flush=True)
    for line in response.iter_lines():
        if line:
            decoded = line.decode("utf-8")
            if decoded.startswith("data: ") and decoded != "data: [DONE]":
                chunk = json.loads(decoded[6:])
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    print(content, end="", flush=True)
    print("\n")


def main() -> None:
    """Run all examples."""
    parser = argparse.ArgumentParser(description="MLC-LLM raw HTTP client examples")
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000",
        help="MLC-LLM server base URL (without /v1)",
    )
    args = parser.parse_args()

    list_models(args.base_url)
    chat_completion_no_stream(args.base_url)
    chat_completion_stream(args.base_url)


if __name__ == "__main__":
    main()
