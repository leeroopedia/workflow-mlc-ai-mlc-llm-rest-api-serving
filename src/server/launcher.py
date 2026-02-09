"""Server launcher for MLC-LLM REST API.

Orchestrates the complete server startup sequence:
  1. Load and validate configuration
  2. Resolve model artifacts
  3. Initialize the AsyncMLCEngine
  4. Configure FastAPI with CORS and endpoints
  5. Start the uvicorn server
"""

import logging
from typing import Optional

from src.engine.config import ServerConfig
from src.models.artifact_manager import (
    check_gpu_availability,
    resolve_model_path,
    validate_model_lib,
)

logger = logging.getLogger(__name__)


def launch_server(config: ServerConfig) -> None:
    """Launch the MLC-LLM REST API server.

    This function performs the full server startup sequence using the MLC-LLM
    library's ``serve()`` interface. It creates an AsyncMLCEngine, wraps it
    in a FastAPI application with CORS middleware and OpenAI-compatible
    endpoints, and starts serving via uvicorn.

    Args:
        config: Server configuration object with all settings.

    Raises:
        ImportError: If mlc_llm is not installed.
        RuntimeError: If model loading or server startup fails.
    """
    # Step 1: Validate model artifacts
    logger.info("Resolving model artifacts...")
    model_path = resolve_model_path(config.model_path)
    model_lib = validate_model_lib(config.model_lib)

    # Step 2: Check GPU availability
    gpu_info = check_gpu_availability()
    logger.info("GPU status:\n%s", gpu_info)

    # Step 3: Log configuration summary
    logger.info("Server configuration:")
    logger.info("  Model:    %s", model_path)
    logger.info("  Device:   %s", config.device)
    logger.info("  Mode:     %s", config.mode)
    logger.info("  Host:     %s", config.host)
    logger.info("  Port:     %d", config.port)
    if config.tensor_parallel_shards:
        logger.info("  TP shards: %d", config.tensor_parallel_shards)
    if config.speculative_mode != "disable":
        logger.info("  Speculative: %s", config.speculative_mode)
    if config.prefix_cache_mode != "disable":
        logger.info("  Prefix cache: %s", config.prefix_cache_mode)

    # Step 4: Import and call MLC-LLM serve
    try:
        from mlc_llm.interface.serve import serve
    except ImportError as e:
        raise ImportError(
            "mlc_llm is not installed. Install it with:\n"
            "  pip install mlc-llm mlc-ai-nightly\n"
            "See https://llm.mlc.ai/docs/install/mlc_llm.html for details."
        ) from e

    logger.info("Starting MLC-LLM REST API server...")
    serve(
        model=model_path,
        device=config.device,
        model_lib=model_lib,
        mode=config.mode,
        enable_debug=config.enable_debug,
        additional_models=config.additional_models,
        tensor_parallel_shards=config.tensor_parallel_shards,
        pipeline_parallel_stages=config.pipeline_parallel_stages,
        opt=config.opt,
        max_num_sequence=config.max_num_sequence,
        max_total_sequence_length=config.max_total_sequence_length,
        max_single_sequence_length=config.max_single_sequence_length,
        prefill_chunk_size=config.prefill_chunk_size,
        sliding_window_size=config.sliding_window_size,
        attention_sink_size=config.attention_sink_size,
        max_history_size=config.max_history_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        speculative_mode=config.speculative_mode,
        spec_draft_length=config.spec_draft_length,
        spec_tree_width=config.spec_tree_width,
        prefix_cache_mode=config.prefix_cache_mode,
        prefix_cache_max_num_recycling_seqs=config.prefix_cache_max_num_recycling_seqs,
        prefill_mode=config.prefill_mode,
        enable_tracing=config.enable_tracing,
        host=config.host,
        port=config.port,
        allow_credentials=config.allow_credentials,
        allow_origins=config.allow_origins,
        allow_methods=config.allow_methods,
        allow_headers=config.allow_headers,
    )


def launch_server_background(
    config: ServerConfig,
) -> "Optional[object]":
    """Launch the server as a background subprocess.

    Uses MLC-LLM's PopenServer to start the server in a separate process,
    useful for testing or programmatic integration.

    Args:
        config: Server configuration object.

    Returns:
        A PopenServer instance that can be used as a context manager.

    Raises:
        ImportError: If mlc_llm is not installed.
    """
    try:
        from mlc_llm.serve.server import PopenServer
    except ImportError as e:
        raise ImportError(
            "mlc_llm is not installed. Install it with:\n"
            "  pip install mlc-llm mlc-ai-nightly"
        ) from e

    server = PopenServer(
        model=config.model_path,
        device=config.device,
        model_lib=config.model_lib,
        mode=config.mode,
        host=config.host,
        port=config.port,
    )
    logger.info(
        "Background server starting on http://%s:%d", config.host, config.port
    )
    return server
