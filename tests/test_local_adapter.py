"""Tests for the local model adapter example."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.local_model.my_local_vlm import MyLocalVLM
from src.adapters.local_model_base import LocalModelBase


class TestMyLocalVLM:
    """Test suite for the example local VLM adapter."""

    def setup_method(self) -> None:
        self.adapter = MyLocalVLM(model_path="test-model")

    def test_inherits_base(self) -> None:
        assert isinstance(self.adapter, LocalModelBase)

    def test_has_interleave_attr(self) -> None:
        assert hasattr(self.adapter, "INTERLEAVE")
        assert isinstance(self.adapter.INTERLEAVE, bool)

    def test_has_allowed_types(self) -> None:
        assert hasattr(self.adapter, "allowed_types")
        assert "text" in self.adapter.allowed_types

    def test_generate_inner_text_only(self) -> None:
        message = [{"type": "text", "value": "Hello, what can you do?"}]
        result = self.adapter.generate_inner(message)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_generate_inner_with_dataset(self) -> None:
        message = [{"type": "text", "value": "Describe the image."}]
        result = self.adapter.generate_inner(message, dataset="MMBench_DEV_EN_V11")
        assert isinstance(result, str)

    def test_use_custom_prompt_returns_bool(self) -> None:
        result = self.adapter.use_custom_prompt("MMBench_DEV_EN_V11")
        assert isinstance(result, bool)

    def test_generate_public_method(self) -> None:
        result = self.adapter.generate("What is this?")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_message_to_promptimg(self) -> None:
        message = [
            {"type": "text", "value": "Describe this."},
        ]
        prompt, image = self.adapter.message_to_promptimg(message)
        assert prompt == "Describe this."
        assert image is None


class TestLocalModelBase:
    """Test the base class interface."""

    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            LocalModelBase()

    def test_preprocess_string(self) -> None:
        result = LocalModelBase._preprocess("hello")
        assert result == [{"type": "text", "value": "hello"}]

    def test_preprocess_dict(self) -> None:
        msg = {"type": "text", "value": "hello"}
        result = LocalModelBase._preprocess(msg)
        assert result == [msg]

    def test_preprocess_list_of_dicts(self) -> None:
        msgs = [
            {"type": "text", "value": "hello"},
            {"type": "image", "value": "/path.jpg"},
        ]
        result = LocalModelBase._preprocess(msgs)
        assert result == msgs
