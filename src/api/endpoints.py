"""OpenAI-compatible API endpoint reference.

This module documents the API endpoints exposed by the MLC-LLM REST server.
The actual endpoint implementations are provided by MLC-LLM's built-in
FastAPI routers (openai_entrypoints, metrics_entrypoints, debug_entrypoints).

This file serves as a reference for the available API surface.
"""

# ============================================================================
# Endpoint Reference
# ============================================================================
#
# The MLC-LLM REST server exposes the following endpoints:
#
# --- Core OpenAI-Compatible Endpoints ---
#
# POST /v1/chat/completions
#   OpenAI-compatible chat completion API.
#   Accepts: ChatCompletionRequest (messages, model, temperature, top_p,
#            max_tokens, stream, tools, response_format, etc.)
#   Returns: ChatCompletionResponse or streaming ChatCompletionStreamResponse
#
# POST /v1/completions
#   OpenAI-compatible text completion API.
#   Accepts: CompletionRequest (prompt, model, temperature, top_p,
#            max_tokens, stream, etc.)
#   Returns: CompletionResponse or streaming CompletionResponse chunks
#
# GET /v1/models
#   List all currently served models.
#   Returns: ListResponse with ModelResponse objects
#
# --- Monitoring ---
#
# GET /metrics
#   Prometheus-compatible metrics endpoint.
#   Returns: Plain text metrics in Prometheus exposition format.
#
# --- Debug Endpoints (when --enable-debug is set) ---
#
# POST /debug/dump_event_trace
#   Dump recorded events in Chrome Trace format.
#
# POST /debug/cuda_profiler_start
#   Start CUDA profiler.
#
# POST /debug/cuda_profiler_stop
#   Stop CUDA profiler.
#
# POST /debug/dump_engine_metrics
#   Dump engine metrics.
#
# POST /debug/reset_engine
#   Reset the engine and clean up metrics.
#
# ============================================================================


ENDPOINT_DESCRIPTIONS = {
    "/v1/chat/completions": {
        "method": "POST",
        "description": "OpenAI-compatible chat completion endpoint",
        "request_body": {
            "messages": "List of message objects with 'role' and 'content'",
            "model": "Model identifier (optional if single model served)",
            "temperature": "Sampling temperature (0.0 - 2.0, default: 1.0)",
            "top_p": "Nucleus sampling parameter (0.0 - 1.0, default: 1.0)",
            "max_tokens": "Maximum tokens to generate",
            "stream": "Enable streaming responses (default: false)",
            "stop": "Stop sequence(s)",
            "tools": "List of tool definitions for function calling",
            "response_format": "Response format specification",
            "n": "Number of completions to generate (default: 1)",
            "frequency_penalty": "Frequency penalty (-2.0 to 2.0, default: 0.0)",
            "presence_penalty": "Presence penalty (-2.0 to 2.0, default: 0.0)",
            "seed": "Random seed for reproducibility",
        },
    },
    "/v1/completions": {
        "method": "POST",
        "description": "OpenAI-compatible text completion endpoint",
        "request_body": {
            "prompt": "Input text prompt (string or token list)",
            "model": "Model identifier (optional if single model served)",
            "temperature": "Sampling temperature (0.0 - 2.0, default: 1.0)",
            "top_p": "Nucleus sampling parameter (0.0 - 1.0, default: 1.0)",
            "max_tokens": "Maximum tokens to generate",
            "stream": "Enable streaming responses (default: false)",
            "stop": "Stop sequence(s)",
            "n": "Number of completions to generate (default: 1)",
        },
    },
    "/v1/models": {
        "method": "GET",
        "description": "List all served models",
    },
    "/metrics": {
        "method": "GET",
        "description": "Prometheus-compatible metrics",
    },
}
