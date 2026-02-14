"""Tests for model registration utilities."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registration.register_model import (
    ModelVariant,
    generate_config_entry,
    generate_init_import,
    generate_model_groups_addition,
    register_model,
)


class TestGenerateConfigEntry:
    def test_single_variant(self) -> None:
        variants = [
            ModelVariant("MyModel-7B", "MyAdapter", "org/model-7b")
        ]
        result = generate_config_entry(variants)
        assert 'partial(MyAdapter, model_path="org/model-7b")' in result
        assert '"MyModel-7B"' in result

    def test_multiple_variants(self) -> None:
        variants = [
            ModelVariant("MyModel-7B", "MyAdapter", "org/model-7b"),
            ModelVariant("MyModel-13B", "MyAdapter", "org/model-13b"),
        ]
        result = generate_config_entry(variants, "my_series")
        assert "my_series = {" in result
        assert '"MyModel-7B"' in result
        assert '"MyModel-13B"' in result

    def test_extra_kwargs(self) -> None:
        variants = [
            ModelVariant(
                "MyModel-7B", "MyAdapter", "org/model-7b",
                extra_kwargs={"max_new_tokens": 512}
            )
        ]
        result = generate_config_entry(variants)
        assert "max_new_tokens=512" in result


class TestGenerateInitImport:
    def test_single_class(self) -> None:
        result = generate_init_import("my_model", ["MyAdapter"])
        assert result == "from .my_model import MyAdapter"

    def test_multiple_classes(self) -> None:
        result = generate_init_import("my_model", ["MyAdapter", "MyAdapterChat"])
        assert "from .my_model import" in result
        assert "MyAdapter" in result
        assert "MyAdapterChat" in result


class TestRegisterModel:
    def test_full_output(self) -> None:
        variants = [
            ModelVariant("MyModel-7B", "MyAdapter", "org/model-7b")
        ]
        result = register_model(variants, "my_series", "my_model")
        assert "STEP 1" in result
        assert "STEP 2" in result
        assert "STEP 3" in result
        assert "from .my_model import" in result
        assert 'partial(MyAdapter' in result
