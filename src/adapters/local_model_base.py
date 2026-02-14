"""Base class for local VLM adapters in VLMEvalKit.

This module documents VLMEvalKit's BaseModel interface and provides a reference
implementation that shows exactly which methods to implement, what their
signatures look like, and how data flows through them.

In VLMEvalKit, local model adapters live in ``vlmeval/vlm/`` and inherit from
``vlmeval.vlm.base.BaseModel``.  The public ``generate()`` method handles input
validation and type normalization; subclasses only need to implement
``generate_inner()``.

Reference source: vlmeval/vlm/base.py
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class LocalModelBase(ABC):
    """Mirror of VLMEvalKit's ``BaseModel`` for documentation and local testing.

    Class Attributes:
        INTERLEAVE (bool): Whether the model can handle interleaved image/text
            sequences. Set ``False`` if the model only accepts a single image
            followed by text.  Default ``False``.
        allowed_types (List[str]): Content types the model accepts.
            Default ``['text', 'image', 'video']``.

    When integrating into VLMEvalKit, your adapter should inherit from
    ``vlmeval.vlm.base.BaseModel`` instead of this class.  This class is
    provided for understanding the interface and offline development.
    """

    INTERLEAVE: bool = False
    allowed_types: List[str] = ["text", "image", "video"]

    def __init__(self) -> None:
        self.dump_image_func = None

    # ------------------------------------------------------------------
    # Methods you MUST implement
    # ------------------------------------------------------------------

    @abstractmethod
    def generate_inner(
        self, message: List[Dict[str, str]], dataset: Optional[str] = None
    ) -> str:
        """Run inference on a single sample and return the prediction text.

        This is the **only mandatory method** for a minimal integration.

        Args:
            message: A list of dicts, each with keys ``type`` and ``value``.
                ``type`` is one of ``'text'``, ``'image'``, or ``'video'``.
                ``value`` is the text string or a file path (for images/video).
                Example::

                    [
                        {"type": "image", "value": "/path/to/image.jpg"},
                        {"type": "text",  "value": "What is in this image?"}
                    ]

            dataset: Optional dataset name (e.g. ``"MMBench_DEV_EN_V11"``).
                Can be used to adjust generation parameters per benchmark.

        Returns:
            The model's text prediction as a single string.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Methods you MAY implement (optional overrides)
    # ------------------------------------------------------------------

    def use_custom_prompt(self, dataset: str) -> bool:
        """Return ``True`` to use model-specific prompt construction for *dataset*.

        If this returns ``True`` for a given dataset, VLMEvalKit calls
        ``self.build_prompt()`` instead of the dataset's default
        ``build_prompt()`` method.

        Args:
            dataset: Name of the evaluation benchmark.

        Returns:
            Whether to use custom prompt building.
        """
        return False

    def build_prompt(
        self, line: Any, dataset: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Build a model-specific prompt from a raw data row.

        Only called when ``use_custom_prompt(dataset)`` returns ``True``.

        Args:
            line: A row from the dataset DataFrame (``pd.Series``).
                Common columns: ``question``, ``image``, ``hint``,
                ``A``/``B``/``C``/``D`` (for MCQ datasets).
            dataset: Name of the benchmark.

        Returns:
            A message list in the same format as ``generate_inner``'s input.
        """
        raise NotImplementedError(
            "build_prompt() must be implemented when use_custom_prompt() returns True"
        )

    def chat_inner(
        self,
        messages: List[Dict[str, Any]],
        dataset: Optional[str] = None,
    ) -> str:
        """Handle multi-turn conversation for benchmarks like MMDU.

        Args:
            messages: A list of conversation turns, each a dict with keys
                ``role`` (``'user'`` or ``'assistant'``) and ``content``
                (a message list like ``generate_inner``'s input).
                The last turn is always from the user.
            dataset: Optional dataset name.

        Returns:
            The model's response string.
        """
        raise NotImplementedError(
            "chat_inner() is required for multi-turn benchmarks"
        )

    # ------------------------------------------------------------------
    # Helper methods (provided by BaseModel in VLMEvalKit)
    # ------------------------------------------------------------------

    def generate(
        self, message: Union[str, Dict, List], dataset: Optional[str] = None
    ) -> str:
        """Public entry point — validates input then delegates to generate_inner.

        In VLMEvalKit this is already implemented on BaseModel.  You do NOT
        need to override this.
        """
        processed = self._preprocess(message)
        for item in processed:
            if item["type"] not in self.allowed_types:
                raise ValueError(f"Unsupported content type: {item['type']}")
        return self.generate_inner(processed, dataset)

    @staticmethod
    def _preprocess(
        message: Union[str, Dict, List],
    ) -> List[Dict[str, str]]:
        """Normalize various input formats to a list of dicts."""
        if isinstance(message, str):
            return [{"type": "text", "value": message}]
        if isinstance(message, dict):
            return [message]
        if isinstance(message, list):
            if all(isinstance(m, dict) for m in message):
                return message
            result = []
            for item in message:
                if isinstance(item, str):
                    result.append({"type": "text", "value": item})
                elif isinstance(item, dict):
                    result.append(item)
            return result
        raise TypeError(f"Unsupported message type: {type(message)}")

    def message_to_promptimg(
        self, message: List[Dict[str, str]], dataset: Optional[str] = None
    ) -> tuple:
        """Extract a single (prompt_text, image_path) pair from message list.

        Utility for models that do not support interleaved input.  Concatenates
        all text items and returns the first image path.

        Returns:
            Tuple of (prompt_text, image_path_or_None).
        """
        texts = [m["value"] for m in message if m["type"] == "text"]
        images = [m["value"] for m in message if m["type"] == "image"]
        prompt = "\n".join(texts)
        image = images[0] if images else None
        return prompt, image
