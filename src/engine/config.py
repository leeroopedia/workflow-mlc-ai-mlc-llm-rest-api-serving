"""Engine configuration for MLC-LLM serving.

Provides a dataclass that maps YAML/CLI configuration to the parameters
accepted by MLC-LLM's AsyncMLCEngine and EngineConfig.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml


@dataclass
class ServerConfig:
    """Complete configuration for the MLC-LLM REST API server.

    This class consolidates model, server, engine, CORS, and advanced
    feature settings into a single configuration object that can be
    loaded from a YAML file or constructed programmatically.

    Attributes:
        model_path: Path or HuggingFace URL of the model.
        model_lib: Optional path to a pre-compiled model library.
        device: Target device string (e.g., "auto", "cuda", "metal").
        host: Server bind address.
        port: Server bind port.
        mode: Engine mode controlling concurrency and memory defaults.
        enable_debug: Whether to expose debug endpoints.
        enable_tracing: Whether to enable request-level tracing.
        allow_credentials: CORS allow-credentials flag.
        allow_origins: CORS allowed origins list.
        allow_methods: CORS allowed methods list.
        allow_headers: CORS allowed headers list.
        max_num_sequence: Max concurrent sequences in KV cache.
        max_total_sequence_length: Max total tokens in KV cache.
        max_single_sequence_length: Max tokens per single sequence.
        prefill_chunk_size: Max tokens per prefill step.
        gpu_memory_utilization: Fraction of GPU memory to use.
        tensor_parallel_shards: Number of GPUs for tensor parallelism.
        pipeline_parallel_stages: Number of pipeline parallel stages.
        opt: JIT optimization level.
        speculative_mode: Speculative decoding strategy.
        spec_draft_length: Tokens to draft per speculative step.
        spec_tree_width: Width of the speculative decoding tree.
        prefix_cache_mode: Prefix caching strategy.
        prefix_cache_max_num_recycling_seqs: Max recycling sequences.
        prefill_mode: Prefill strategy (chunked or hybrid).
        sliding_window_size: Sliding window attention size.
        attention_sink_size: Number of attention sinks for SWA.
        max_history_size: Max RNN state history rollback.
        additional_models: Additional models to serve simultaneously.
    """

    # Model
    model_path: str = "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
    model_lib: Optional[str] = None
    device: str = "auto"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    mode: Literal["local", "interactive", "server"] = "local"
    enable_debug: bool = False
    enable_tracing: bool = False

    # CORS
    allow_credentials: bool = False
    allow_origins: List[str] = field(default_factory=lambda: ["*"])
    allow_methods: List[str] = field(default_factory=lambda: ["*"])
    allow_headers: List[str] = field(default_factory=lambda: ["*"])

    # Engine overrides
    max_num_sequence: Optional[int] = None
    max_total_sequence_length: Optional[int] = None
    max_single_sequence_length: Optional[int] = None
    prefill_chunk_size: Optional[int] = None
    gpu_memory_utilization: Optional[float] = None
    tensor_parallel_shards: Optional[int] = None
    pipeline_parallel_stages: Optional[int] = None
    opt: Optional[str] = None

    # Advanced features
    speculative_mode: Literal["disable", "small_draft", "eagle", "medusa"] = "disable"
    spec_draft_length: Optional[int] = None
    spec_tree_width: Optional[int] = None
    prefix_cache_mode: Literal["disable", "radix"] = "radix"
    prefix_cache_max_num_recycling_seqs: Optional[int] = None
    prefill_mode: Literal["chunked", "hybrid"] = "hybrid"
    sliding_window_size: Optional[int] = None
    attention_sink_size: Optional[int] = None
    max_history_size: Optional[int] = None

    # Additional models
    additional_models: List[Union[str, Tuple[str, str]]] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "ServerConfig":
        """Load configuration from a YAML file.

        Args:
            config_path: Path to the YAML configuration file.

        Returns:
            A populated ServerConfig instance.

        Raises:
            FileNotFoundError: If the config file does not exist.
            yaml.YAMLError: If the YAML is malformed.
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r") as f:
            raw: Dict[str, Any] = yaml.safe_load(f) or {}

        model_cfg = raw.get("model", {})
        server_cfg = raw.get("server", {})
        cors_cfg = raw.get("cors", {})
        engine_cfg = raw.get("engine", {})
        advanced_cfg = raw.get("advanced", {})

        additional_models_raw = raw.get("additional_models", [])
        additional_models: List[Union[str, Tuple[str, str]]] = []
        for entry in additional_models_raw:
            if isinstance(entry, list) and len(entry) == 2:
                additional_models.append(tuple(entry))
            else:
                additional_models.append(str(entry))

        return cls(
            model_path=model_cfg.get("path", cls.model_path),
            model_lib=model_cfg.get("model_lib"),
            device=model_cfg.get("device", cls.device),
            host=server_cfg.get("host", cls.host),
            port=server_cfg.get("port", cls.port),
            mode=server_cfg.get("mode", cls.mode),
            enable_debug=server_cfg.get("enable_debug", cls.enable_debug),
            enable_tracing=server_cfg.get("enable_tracing", cls.enable_tracing),
            allow_credentials=cors_cfg.get("allow_credentials", cls.allow_credentials),
            allow_origins=cors_cfg.get("allow_origins", ["*"]),
            allow_methods=cors_cfg.get("allow_methods", ["*"]),
            allow_headers=cors_cfg.get("allow_headers", ["*"]),
            max_num_sequence=engine_cfg.get("max_num_sequence"),
            max_total_sequence_length=engine_cfg.get("max_total_sequence_length"),
            max_single_sequence_length=engine_cfg.get("max_single_sequence_length"),
            prefill_chunk_size=engine_cfg.get("prefill_chunk_size"),
            gpu_memory_utilization=engine_cfg.get("gpu_memory_utilization"),
            tensor_parallel_shards=engine_cfg.get("tensor_parallel_shards"),
            pipeline_parallel_stages=engine_cfg.get("pipeline_parallel_stages"),
            opt=engine_cfg.get("opt"),
            speculative_mode=advanced_cfg.get("speculative_mode", cls.speculative_mode),
            spec_draft_length=advanced_cfg.get("spec_draft_length"),
            spec_tree_width=advanced_cfg.get("spec_tree_width"),
            prefix_cache_mode=advanced_cfg.get("prefix_cache_mode", cls.prefix_cache_mode),
            prefix_cache_max_num_recycling_seqs=advanced_cfg.get(
                "prefix_cache_max_num_recycling_seqs"
            ),
            prefill_mode=advanced_cfg.get("prefill_mode", cls.prefill_mode),
            sliding_window_size=advanced_cfg.get("sliding_window_size"),
            attention_sink_size=advanced_cfg.get("attention_sink_size"),
            max_history_size=advanced_cfg.get("max_history_size"),
            additional_models=additional_models,
        )
