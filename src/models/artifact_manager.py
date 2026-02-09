"""Model artifact preparation and validation.

Handles downloading pre-quantized models from HuggingFace and
validating that all required artifacts are present before serving.
"""

import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def resolve_model_path(model: str) -> str:
    """Resolve a model specification to a usable path.

    MLC-LLM supports several model path formats:
      - Local directory path: "./dist/MyModel-q4f16_1-MLC"
      - HuggingFace URL: "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"

    For HuggingFace models, MLC-LLM handles download and caching internally
    via its ``get_or_download_model`` function. This helper validates that
    local paths exist and logs informational messages about HF downloads.

    Args:
        model: Model path string (local path or HF:// URL).

    Returns:
        The validated model path string, unchanged.

    Raises:
        FileNotFoundError: If a local path is specified but does not exist.
    """
    if model.startswith("HF://") or model.startswith("https://"):
        logger.info("Model will be downloaded from HuggingFace: %s", model)
        logger.info(
            "First-time download may take several minutes depending on model size."
        )
        return model

    local_path = Path(model)
    if not local_path.exists():
        raise FileNotFoundError(
            f"Model directory not found: {local_path}\n"
            "Provide a valid local path or use an HF:// URL for automatic download."
        )

    config_path = local_path / "mlc-chat-config.json"
    if not config_path.exists():
        logger.warning(
            "mlc-chat-config.json not found in %s. "
            "The model may not have been compiled with MLC-LLM. "
            "JIT compilation will be attempted.",
            local_path,
        )

    return model


def validate_model_lib(model_lib: Optional[str]) -> Optional[str]:
    """Validate a pre-compiled model library path.

    Args:
        model_lib: Path to a compiled model library file, or None.

    Returns:
        The validated path string, or None.

    Raises:
        FileNotFoundError: If the path is specified but does not exist.
    """
    if model_lib is None:
        logger.info(
            "No pre-compiled model library specified. "
            "MLC-LLM will use JIT compilation (adds startup latency)."
        )
        return None

    lib_path = Path(model_lib)
    if not lib_path.exists():
        raise FileNotFoundError(f"Model library not found: {lib_path}")

    logger.info("Using pre-compiled model library: %s", lib_path)
    return model_lib


def check_gpu_availability() -> str:
    """Check for available GPU devices and return a summary.

    Returns:
        A human-readable string describing available GPU devices.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            gpus = result.stdout.strip().split("\n")
            summary = f"Found {len(gpus)} NVIDIA GPU(s):\n"
            for i, gpu in enumerate(gpus):
                summary += f"  [{i}] {gpu.strip()}\n"
            return summary
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return (
        "No NVIDIA GPUs detected via nvidia-smi. "
        "MLC-LLM will attempt to use the device specified in configuration. "
        "Supported backends: CUDA, Metal (macOS), Vulkan, ROCm."
    )
