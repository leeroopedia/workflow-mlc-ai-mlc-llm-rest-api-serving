"""Tests for model artifact management."""

import json
from pathlib import Path

import pytest

from src.models.artifact_manager import resolve_model_path, validate_model_lib


class TestResolveModelPath:
    """Tests for resolve_model_path."""

    def test_hf_url_passthrough(self) -> None:
        """HuggingFace URLs are returned as-is."""
        url = "HF://mlc-ai/Llama-3-8B-Instruct-q4f16_1-MLC"
        assert resolve_model_path(url) == url

    def test_https_url_passthrough(self) -> None:
        """HTTPS URLs are returned as-is."""
        url = "https://huggingface.co/mlc-ai/model"
        assert resolve_model_path(url) == url

    def test_local_path_not_found(self) -> None:
        """Raise FileNotFoundError for missing local paths."""
        with pytest.raises(FileNotFoundError, match="Model directory not found"):
            resolve_model_path("/nonexistent/model/path")

    def test_local_path_exists(self, tmp_path: Path) -> None:
        """Accept existing local directories."""
        model_dir = tmp_path / "test-model"
        model_dir.mkdir()
        (model_dir / "mlc-chat-config.json").write_text("{}")

        result = resolve_model_path(str(model_dir))
        assert result == str(model_dir)


class TestValidateModelLib:
    """Tests for validate_model_lib."""

    def test_none_returns_none(self) -> None:
        """None input returns None (JIT will be used)."""
        assert validate_model_lib(None) is None

    def test_existing_file(self, tmp_path: Path) -> None:
        """Accept existing library files."""
        lib_file = tmp_path / "model.so"
        lib_file.write_text("fake library")

        result = validate_model_lib(str(lib_file))
        assert result == str(lib_file)

    def test_missing_file(self) -> None:
        """Raise FileNotFoundError for missing library files."""
        with pytest.raises(FileNotFoundError, match="Model library not found"):
            validate_model_lib("/nonexistent/model.so")
