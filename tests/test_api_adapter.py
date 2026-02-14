"""Tests for the API model adapter example."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.api_model.my_api_vlm import MyAPIVLM
from src.adapters.api_model_base import APIModelBase


class TestMyAPIVLM:
    """Test suite for the example API VLM adapter."""

    def setup_method(self) -> None:
        self.adapter = MyAPIVLM(model="test-api-model", retry=2, wait=0)

    def test_inherits_base(self) -> None:
        assert isinstance(self.adapter, APIModelBase)

    def test_has_retry_attr(self) -> None:
        assert self.adapter.retry == 2

    def test_has_fail_msg(self) -> None:
        assert "Failed" in self.adapter.fail_msg

    def test_generate_inner_returns_tuple(self) -> None:
        message = [{"type": "text", "value": "Hello"}]
        result = self.adapter.generate_inner(message)
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_generate_inner_success_code(self) -> None:
        message = [{"type": "text", "value": "What can you do?"}]
        ret_code, answer, log = self.adapter.generate_inner(message)
        assert ret_code == 0
        assert isinstance(answer, str)
        assert len(answer) > 0

    def test_generate_public_method(self) -> None:
        result = self.adapter.generate("Hello, what can you do?")
        assert isinstance(result, str)
        assert len(result) > 0


class TestAPIModelBase:
    """Test the API base class interface."""

    def test_cannot_instantiate_abstract(self) -> None:
        with pytest.raises(TypeError):
            APIModelBase()

    def test_preprocess_string(self) -> None:
        result = APIModelBase._preprocess("hello")
        assert result == [{"type": "text", "value": "hello"}]
