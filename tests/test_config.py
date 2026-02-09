"""Tests for server configuration loading."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.engine.config import ServerConfig


class TestServerConfig:
    """Tests for the ServerConfig dataclass."""

    def test_default_values(self) -> None:
        """Verify sensible defaults are set."""
        config = ServerConfig()
        assert config.host == "127.0.0.1"
        assert config.port == 8000
        assert config.mode == "local"
        assert config.device == "auto"
        assert config.enable_debug is False
        assert config.prefix_cache_mode == "radix"
        assert config.speculative_mode == "disable"

    def test_from_yaml_minimal(self, tmp_path: Path) -> None:
        """Load a minimal YAML config."""
        yaml_content = {
            "model": {"path": "HF://mlc-ai/test-model"},
            "server": {"port": 9000},
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(yaml_content, f)

        config = ServerConfig.from_yaml(config_file)
        assert config.model_path == "HF://mlc-ai/test-model"
        assert config.port == 9000
        assert config.host == "127.0.0.1"  # default preserved

    def test_from_yaml_full(self, tmp_path: Path) -> None:
        """Load a fully-specified YAML config."""
        yaml_content = {
            "model": {
                "path": "./local-model",
                "model_lib": "./model.so",
                "device": "cuda:0",
            },
            "server": {
                "host": "0.0.0.0",
                "port": 8080,
                "mode": "server",
                "enable_debug": True,
                "enable_tracing": True,
            },
            "cors": {
                "allow_credentials": True,
                "allow_origins": ["https://example.com"],
                "allow_methods": ["GET", "POST"],
                "allow_headers": ["Authorization"],
            },
            "engine": {
                "max_num_sequence": 32,
                "gpu_memory_utilization": 0.9,
                "tensor_parallel_shards": 4,
            },
            "advanced": {
                "speculative_mode": "eagle",
                "prefix_cache_mode": "radix",
                "prefill_mode": "hybrid",
            },
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(yaml_content, f)

        config = ServerConfig.from_yaml(config_file)
        assert config.model_path == "./local-model"
        assert config.model_lib == "./model.so"
        assert config.device == "cuda:0"
        assert config.host == "0.0.0.0"
        assert config.port == 8080
        assert config.mode == "server"
        assert config.enable_debug is True
        assert config.allow_credentials is True
        assert config.allow_origins == ["https://example.com"]
        assert config.max_num_sequence == 32
        assert config.gpu_memory_utilization == 0.9
        assert config.tensor_parallel_shards == 4
        assert config.speculative_mode == "eagle"

    def test_from_yaml_missing_file(self) -> None:
        """Raise FileNotFoundError for missing config."""
        with pytest.raises(FileNotFoundError):
            ServerConfig.from_yaml("/nonexistent/config.yaml")

    def test_from_yaml_additional_models(self, tmp_path: Path) -> None:
        """Load additional models from YAML."""
        yaml_content = {
            "model": {"path": "HF://mlc-ai/main-model"},
            "additional_models": [
                "HF://mlc-ai/model-2",
                ["HF://mlc-ai/model-3", "./model3.so"],
            ],
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(yaml_content, f)

        config = ServerConfig.from_yaml(config_file)
        assert len(config.additional_models) == 2
        assert config.additional_models[0] == "HF://mlc-ai/model-2"
        assert config.additional_models[1] == ("HF://mlc-ai/model-3", "./model3.so")
