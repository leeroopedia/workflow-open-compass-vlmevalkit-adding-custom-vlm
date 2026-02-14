"""Utilities for registering a custom VLM in VLMEvalKit's config.

After implementing your model adapter, you need to register it so that
VLMEvalKit can discover it by name.  This involves three steps:

1. Add an import in ``vlmeval/vlm/__init__.py`` (or ``vlmeval/api/__init__.py``).
2. Create a dictionary entry mapping model name(s) to ``functools.partial()``
   constructor calls in ``vlmeval/config.py``.
3. Add that dictionary to the ``model_groups`` list in ``vlmeval/config.py``
   so it gets merged into ``supported_VLM``.

This module provides helpers that generate the exact code snippets you need.

Reference source: vlmeval/config.py (L1999-2019)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ModelVariant:
    """Describes a single model variant to register.

    Attributes:
        name: Display name used with ``--model`` in ``run.py``.
            Example: ``"MyModel-7B"``.
        class_name: The Python class name of the adapter.
            Example: ``"MyModelAdapter"``.
        model_path: HuggingFace model ID or local path.
            Example: ``"my-org/my-model-7b"``.
        extra_kwargs: Additional constructor keyword arguments.
    """

    name: str
    class_name: str
    model_path: str
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)


def generate_config_entry(
    variants: List[ModelVariant],
    dict_name: str = "my_model_series",
) -> str:
    """Generate the Python code to add to ``vlmeval/config.py``.

    Args:
        variants: List of model variants to register.
        dict_name: Name for the dictionary variable in config.py.

    Returns:
        A string of Python code ready to paste into vlmeval/config.py.

    Example::

        >>> variants = [
        ...     ModelVariant("MyModel-7B", "MyModelAdapter", "my-org/my-model-7b"),
        ...     ModelVariant("MyModel-13B", "MyModelAdapter", "my-org/my-model-13b"),
        ... ]
        >>> print(generate_config_entry(variants))
        my_model_series = {
            "MyModel-7B": partial(MyModelAdapter, model_path="my-org/my-model-7b"),
            "MyModel-13B": partial(MyModelAdapter, model_path="my-org/my-model-13b"),
        }
    """
    lines = [f'{dict_name} = {{']
    for v in variants:
        kwargs_parts = [f'model_path="{v.model_path}"']
        for key, val in v.extra_kwargs.items():
            if isinstance(val, str):
                kwargs_parts.append(f'{key}="{val}"')
            else:
                kwargs_parts.append(f"{key}={val!r}")
        kwargs_str = ", ".join(kwargs_parts)
        lines.append(f'    "{v.name}": partial({v.class_name}, {kwargs_str}),')
    lines.append("}")
    return "\n".join(lines)


def generate_init_import(
    module_file: str,
    class_names: List[str],
) -> str:
    """Generate the import line for ``vlmeval/vlm/__init__.py``.

    Args:
        module_file: Python filename (without .py) in vlmeval/vlm/.
            Example: ``"my_model"``
        class_names: List of class names to import.

    Returns:
        The import statement to add.

    Example::

        >>> print(generate_init_import("my_model", ["MyModelAdapter"]))
        from .my_model import MyModelAdapter
    """
    classes = ", ".join(class_names)
    return f"from .{module_file} import {classes}"


def generate_model_groups_addition(dict_name: str) -> str:
    """Generate the line to add the dict to model_groups in config.py.

    Args:
        dict_name: The dictionary variable name.

    Returns:
        Instruction showing what to add to the model_groups list.

    Example::

        >>> print(generate_model_groups_addition("my_model_series"))
        # Add 'my_model_series' to the model_groups list in vlmeval/config.py:
        # model_groups = [
        #     ...,
        #     my_model_series,  # <-- add this line
        # ]
    """
    return (
        f"# Add '{dict_name}' to the model_groups list in vlmeval/config.py:\n"
        f"# model_groups = [\n"
        f"#     ...,\n"
        f"#     {dict_name},  # <-- add this line\n"
        f"# ]"
    )


def register_model(
    variants: List[ModelVariant],
    dict_name: str = "my_model_series",
    module_file: str = "my_model",
) -> str:
    """Generate all registration code needed for VLMEvalKit integration.

    This is a convenience function that combines all three registration
    steps into a single output.

    Args:
        variants: List of model variants.
        dict_name: Dictionary variable name for config.py.
        module_file: Python module filename (without .py).

    Returns:
        Complete instructions with code snippets.
    """
    class_names = list({v.class_name for v in variants})

    sections = []

    # Step 1: __init__.py import
    sections.append("=" * 60)
    sections.append("STEP 1: Add import to vlmeval/vlm/__init__.py")
    sections.append("=" * 60)
    sections.append("")
    sections.append(generate_init_import(module_file, class_names))
    sections.append("")

    # Step 2: config.py dict entry
    sections.append("=" * 60)
    sections.append("STEP 2: Add dictionary to vlmeval/config.py")
    sections.append("=" * 60)
    sections.append("")
    sections.append(generate_config_entry(variants, dict_name))
    sections.append("")

    # Step 3: model_groups addition
    sections.append("=" * 60)
    sections.append("STEP 3: Add to model_groups list in vlmeval/config.py")
    sections.append("=" * 60)
    sections.append("")
    sections.append(generate_model_groups_addition(dict_name))

    return "\n".join(sections)
