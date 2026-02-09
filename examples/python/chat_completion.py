#!/usr/bin/env python3
"""Example: Chat completion using the OpenAI Python SDK.

Demonstrates how to send chat completion requests to the MLC-LLM server
using the official OpenAI SDK. Both streaming and non-streaming modes
are shown.

Prerequisites:
    1. Start the server:  python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
    2. Install openai:    pip install openai

Usage:
    python examples/python/chat_completion.py
    python examples/python/chat_completion.py --base-url http://localhost:8080/v1
"""

import argparse

from openai import OpenAI


def non_streaming_example(client: OpenAI) -> None:
    """Send a non-streaming chat completion request."""
    print("=" * 50)
    print("Non-Streaming Chat Completion")
    print("=" * 50)

    response = client.chat.completions.create(
        model="default",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        temperature=0.7,
        max_tokens=256,
    )

    print(f"Model: {response.model}")
    print(f"Response: {response.choices[0].message.content}")
    print(f"Finish reason: {response.choices[0].finish_reason}")
    if response.usage:
        print(
            f"Tokens: {response.usage.prompt_tokens} prompt + "
            f"{response.usage.completion_tokens} completion = "
            f"{response.usage.total_tokens} total"
        )
    print()


def streaming_example(client: OpenAI) -> None:
    """Send a streaming chat completion request."""
    print("=" * 50)
    print("Streaming Chat Completion")
    print("=" * 50)

    stream = client.chat.completions.create(
        model="default",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Write a haiku about machine learning."},
        ],
        temperature=0.9,
        max_tokens=128,
        stream=True,
    )

    print("Response: ", end="", flush=True)
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
    print("\n")


def multi_turn_example(client: OpenAI) -> None:
    """Demonstrate a multi-turn conversation."""
    print("=" * 50)
    print("Multi-Turn Conversation")
    print("=" * 50)

    messages = [
        {"role": "system", "content": "You are a helpful math tutor."},
    ]

    questions = [
        "What is 15 * 23?",
        "Can you explain how you calculated that?",
        "Now what is that result divided by 5?",
    ]

    for question in questions:
        messages.append({"role": "user", "content": question})
        print(f"User: {question}")

        response = client.chat.completions.create(
            model="default",
            messages=messages,
            temperature=0.3,
            max_tokens=256,
        )

        assistant_message = response.choices[0].message.content
        messages.append({"role": "assistant", "content": assistant_message})
        print(f"Assistant: {assistant_message}\n")


def main() -> None:
    """Run all examples."""
    parser = argparse.ArgumentParser(description="MLC-LLM chat completion examples")
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="MLC-LLM server base URL",
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="not-needed")

    non_streaming_example(client)
    streaming_example(client)
    multi_turn_example(client)


if __name__ == "__main__":
    main()
