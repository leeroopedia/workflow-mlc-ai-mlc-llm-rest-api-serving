#!/usr/bin/env python3
"""Example: Text completion using the OpenAI Python SDK.

Demonstrates the /v1/completions endpoint for prompt-based text generation
(as opposed to chat-based generation).

Prerequisites:
    1. Start the server:  python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
    2. Install openai:    pip install openai

Usage:
    python examples/python/text_completion.py
"""

import argparse

from openai import OpenAI


def text_completion_example(client: OpenAI) -> None:
    """Send a text completion request."""
    print("=" * 50)
    print("Text Completion")
    print("=" * 50)

    response = client.completions.create(
        model="default",
        prompt="The benefits of open-source language models include",
        temperature=0.7,
        max_tokens=200,
    )

    print(f"Prompt: The benefits of open-source language models include")
    print(f"Completion: {response.choices[0].text}")
    print(f"Finish reason: {response.choices[0].finish_reason}")
    print()


def streaming_text_completion(client: OpenAI) -> None:
    """Send a streaming text completion request."""
    print("=" * 50)
    print("Streaming Text Completion")
    print("=" * 50)

    prompt = "Once upon a time in a world powered by AI,"
    print(f"Prompt: {prompt}")
    print("Completion: ", end="", flush=True)

    stream = client.completions.create(
        model="default",
        prompt=prompt,
        temperature=0.9,
        max_tokens=150,
        stream=True,
    )

    for chunk in stream:
        if chunk.choices[0].text:
            print(chunk.choices[0].text, end="", flush=True)
    print("\n")


def main() -> None:
    """Run all examples."""
    parser = argparse.ArgumentParser(description="MLC-LLM text completion examples")
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="MLC-LLM server base URL",
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="not-needed")

    text_completion_example(client)
    streaming_text_completion(client)


if __name__ == "__main__":
    main()
