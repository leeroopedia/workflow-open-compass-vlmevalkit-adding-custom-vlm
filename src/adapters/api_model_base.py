"""Base class for API-based VLM adapters in VLMEvalKit.

API model adapters live in ``vlmeval/api/`` and inherit from
``vlmeval.api.base.BaseAPI``.  The key difference from local models is that
``generate_inner()`` returns a tuple ``(ret_code, answer, log)`` and the base
class provides automatic retry logic with exponential back-off.

Reference source: vlmeval/api/base.py
"""

from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class APIModelBase(ABC):
    """Mirror of VLMEvalKit's ``BaseAPI`` for documentation and local testing.

    Constructor Args:
        retry (int): Number of retries on failure. Default ``10``.
        wait (int): Base wait time (seconds) between retries. Default ``1``.
        system_prompt (str | None): System prompt prepended to requests.
        verbose (bool): Whether to log detailed request/response info.
        fail_msg (str): Fallback message returned after all retries fail.

    When integrating into VLMEvalKit, inherit from
    ``vlmeval.api.base.BaseAPI`` instead of this class.
    """

    INTERLEAVE: bool = True
    allowed_types: List[str] = ["text", "image", "video"]

    def __init__(
        self,
        retry: int = 10,
        wait: int = 1,
        system_prompt: Optional[str] = None,
        verbose: bool = True,
        fail_msg: str = "Failed to obtain answer via API.",
        **kwargs: Any,
    ) -> None:
        self.retry = retry
        self.wait = wait
        self.system_prompt = system_prompt
        self.verbose = verbose
        self.fail_msg = fail_msg
        self.default_kwargs = kwargs

    # ------------------------------------------------------------------
    # Methods you MUST implement
    # ------------------------------------------------------------------

    @abstractmethod
    def generate_inner(
        self, inputs: List[Dict[str, str]], **kwargs: Any
    ) -> Tuple[int, str, str]:
        """Send a request to the model API and return the result.

        Unlike the local-model version, this returns a **tuple** so the
        base class can decide whether to retry.

        Args:
            inputs: Normalized message list (same format as local models).
            **kwargs: Additional generation parameters.

        Returns:
            A tuple of ``(ret_code, answer, log)`` where:
            - ``ret_code``: ``0`` for success, non-zero for failure.
            - ``answer``: The model's text response.
            - ``log``: A log string or the raw HTTP response for debugging.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Methods you MAY implement
    # ------------------------------------------------------------------

    def chat_inner(
        self, inputs: List[Dict[str, Any]], **kwargs: Any
    ) -> Tuple[int, str, str]:
        """Handle multi-turn conversations via the API.

        The default BaseAPI implementation in VLMEvalKit delegates to
        ``generate_inner`` with progressive turn-dropping on failure.

        Args:
            inputs: Conversation messages with ``role`` and ``content``.
            **kwargs: Additional parameters.

        Returns:
            Same tuple format as ``generate_inner``.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Provided by BaseAPI — shown for reference
    # ------------------------------------------------------------------

    def generate(
        self, message: Union[str, Dict, List], **kwargs: Any
    ) -> str:
        """Public entry point with retry logic.

        Calls ``generate_inner`` up to ``self.retry`` times with randomized
        back-off.  Returns the answer string on success, or ``self.fail_msg``
        after exhausting all retries.
        """
        processed = self._preprocess(message)
        merged_kwargs = {**self.default_kwargs, **kwargs}

        answer = None
        time.sleep(random.random() * 0.5)

        for i in range(self.retry):
            try:
                ret_code, answer, log = self.generate_inner(
                    processed, **merged_kwargs
                )
                if ret_code == 0 and self.fail_msg not in answer and answer != "":
                    return answer
                elif self.verbose:
                    logger.info(
                        "RetCode: %d | Answer: %s | Log: %s", ret_code, answer, log
                    )
            except Exception as err:
                if self.verbose:
                    logger.error("Attempt %d failed: %s: %s", i, type(err).__name__, err)
            time.sleep(random.random() * self.wait * 2)

        return self.fail_msg if answer in ("", None) else answer

    @staticmethod
    def _preprocess(
        message: Union[str, Dict, List],
    ) -> List[Dict[str, str]]:
        """Normalize input formats to list-of-dicts."""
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
