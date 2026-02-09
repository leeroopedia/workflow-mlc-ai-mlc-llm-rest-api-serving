#!/usr/bin/env python3
"""Launch the MLC-LLM REST API server.

Usage:
    # Using YAML config (recommended):
    python scripts/serve.py --config config/serving_config.yaml

    # Using CLI arguments (quick start):
    python scripts/serve.py --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"

    # Production mode with custom host/port:
    python scripts/serve.py \\
        --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \\
        --mode server \\
        --host 0.0.0.0 \\
        --port 8080

    # With tensor parallelism (multi-GPU):
    python scripts/serve.py \\
        --model "HF://mlc-ai/Llama-3-70B-Instruct-q4f16_1-MLC" \\
        --mode server \\
        --tensor-parallel-shards 4

    # With speculative decoding:
    python scripts/serve.py \\
        --model "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC" \\
        --speculative-mode small_draft \\
        --spec-draft-length 4

    python scripts/serve.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.config import ServerConfig
from src.server.launcher import launch_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Launch the MLC-LLM REST API server with OpenAI-compatible endpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Config file (takes precedence over individual args when specified)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file. If provided, other arguments serve as overrides.",
    )

    # Model settings
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help='Model path or HuggingFace URL (e.g., "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC")',
    )
    parser.add_argument(
        "--model-lib",
        type=str,
        default=None,
        help="Path to pre-compiled model library (.so/.dylib). Omit for JIT compilation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Target device: "auto", "cuda", "cuda:0", "metal", "vulkan", "rocm" (default: "auto")',
    )

    # Server settings
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help='Server bind address (default: "127.0.0.1"). Use "0.0.0.0" for network access.',
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port (default: 8000)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["local", "interactive", "server"],
        default=None,
        help='Engine mode: "local" (dev), "interactive" (single-user), "server" (production)',
    )
    parser.add_argument(
        "--enable-debug",
        action="store_true",
        default=None,
        help="Enable debug endpoints (/debug/*)",
    )
    parser.add_argument(
        "--enable-tracing",
        action="store_true",
        default=None,
        help="Enable request-level tracing (Chrome Trace format)",
    )

    # Engine overrides
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Fraction of GPU memory to use (0.0-1.0, default: 0.85)",
    )
    parser.add_argument(
        "--tensor-parallel-shards",
        type=int,
        default=None,
        help="Number of GPUs for tensor parallelism",
    )
    parser.add_argument(
        "--max-num-sequence",
        type=int,
        default=None,
        help="Maximum concurrent sequences in KV cache",
    )

    # Advanced features
    parser.add_argument(
        "--speculative-mode",
        type=str,
        choices=["disable", "small_draft", "eagle", "medusa"],
        default=None,
        help="Speculative decoding strategy",
    )
    parser.add_argument(
        "--spec-draft-length",
        type=int,
        default=None,
        help="Tokens per speculative draft step (0 = adaptive)",
    )
    parser.add_argument(
        "--prefix-cache-mode",
        type=str,
        choices=["disable", "radix"],
        default=None,
        help='Prefix caching mode (default: "radix")',
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    # Load base config from YAML or defaults
    if args.config:
        logger.info("Loading configuration from %s", args.config)
        config = ServerConfig.from_yaml(args.config)
    else:
        config = ServerConfig()

    # Apply CLI overrides (CLI args take precedence over YAML)
    if args.model is not None:
        config.model_path = args.model
    if args.model_lib is not None:
        config.model_lib = args.model_lib
    if args.device is not None:
        config.device = args.device
    if args.host is not None:
        config.host = args.host
    if args.port is not None:
        config.port = args.port
    if args.mode is not None:
        config.mode = args.mode
    if args.enable_debug is not None:
        config.enable_debug = args.enable_debug
    if args.enable_tracing is not None:
        config.enable_tracing = args.enable_tracing
    if args.gpu_memory_utilization is not None:
        config.gpu_memory_utilization = args.gpu_memory_utilization
    if args.tensor_parallel_shards is not None:
        config.tensor_parallel_shards = args.tensor_parallel_shards
    if args.max_num_sequence is not None:
        config.max_num_sequence = args.max_num_sequence
    if args.speculative_mode is not None:
        config.speculative_mode = args.speculative_mode
    if args.spec_draft_length is not None:
        config.spec_draft_length = args.spec_draft_length
    if args.prefix_cache_mode is not None:
        config.prefix_cache_mode = args.prefix_cache_mode

    # Launch
    logger.info("=" * 60)
    logger.info("MLC-LLM REST API Server")
    logger.info("=" * 60)

    launch_server(config)


if __name__ == "__main__":
    main()
