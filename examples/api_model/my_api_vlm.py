"""Example: API-based VLM adapter for VLMEvalKit.

This file demonstrates how to implement an API-based VLM adapter for
models accessed via HTTP endpoints (e.g., proprietary APIs).

API adapters live in ``vlmeval/api/`` and inherit from ``BaseAPI``.
The key difference from local adapters:
- ``generate_inner()`` returns ``(ret_code, answer, log)`` instead of a string.
- The base class provides retry logic with exponential back-off.

To use this in VLMEvalKit:
  1. Copy this file to ``vlmeval/api/my_api_vlm.py``
  2. Change the base class to ``from .base import BaseAPI``
  3. Register in ``vlmeval/config.py``
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

# --- For standalone development ---
# When copying to VLMEvalKit, replace with:
#   from .base import BaseAPI
from src.adapters.api_model_base import APIModelBase

logger = logging.getLogger(__name__)


class MyAPIVLM(APIModelBase):
    """Example API-based VLM adapter.

    Replace the HTTP request logic with calls to your model's API endpoint.
    The base class handles retry logic — you just need to implement the
    single-attempt request in ``generate_inner``.
    """

    INTERLEAVE = True
    allowed_types = ["text", "image"]

    def __init__(
        self,
        model: str = "my-vlm-api-v1",
        retry: int = 10,
        wait: int = 1,
        key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        verbose: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            retry=retry, wait=wait, verbose=verbose, **kwargs
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Load API key from parameter or environment
        self.api_key = key or os.environ.get("MY_VLM_API_KEY", "")
        if not self.api_key:
            logger.warning(
                "No API key found. Set MY_VLM_API_KEY environment variable "
                "or pass key= to constructor."
            )

        # Configure API endpoint
        self.api_base = os.environ.get(
            "MY_VLM_API_BASE", "https://api.example.com/v1/chat/completions"
        )

    def _encode_image(self, image_path: str) -> str:
        """Encode a local image file to base64 for API transmission."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _build_api_messages(
        self, inputs: List[Dict[str, str]]
    ) -> List[Dict[str, Any]]:
        """Convert VLMEvalKit message format to API request format.

        Adapts the standardized ``[{"type": "text"/"image", "value": ...}]``
        format into whatever your API expects.
        """
        content_parts: List[Dict[str, Any]] = []

        for item in inputs:
            if item["type"] == "text":
                content_parts.append({
                    "type": "text",
                    "text": item["value"],
                })
            elif item["type"] == "image":
                # Most APIs accept base64-encoded images
                b64 = self._encode_image(item["value"])
                content_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                    },
                })

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": content_parts})

        return messages

    def generate_inner(
        self, inputs: List[Dict[str, str]], **kwargs: Any
    ) -> Tuple[int, str, str]:
        """Send a single request to the model API.

        Args:
            inputs: Normalized message list from VLMEvalKit.
            **kwargs: Additional parameters.

        Returns:
            Tuple of (ret_code, answer, log):
            - ret_code: 0 for success, non-zero for failure.
            - answer: The model's text response.
            - log: Raw API response or error details for debugging.
        """
        # =============================================
        # REPLACE THIS with your actual API call:
        # =============================================
        # import requests
        #
        # messages = self._build_api_messages(inputs)
        #
        # headers = {
        #     "Authorization": f"Bearer {self.api_key}",
        #     "Content-Type": "application/json",
        # }
        # payload = {
        #     "model": self.model,
        #     "messages": messages,
        #     "temperature": self.temperature,
        #     "max_tokens": self.max_tokens,
        # }
        #
        # try:
        #     resp = requests.post(
        #         self.api_base, headers=headers, json=payload, timeout=120
        #     )
        #     resp.raise_for_status()
        #     data = resp.json()
        #     answer = data["choices"][0]["message"]["content"]
        #     return 0, answer, resp.text
        # except requests.exceptions.RequestException as e:
        #     return -1, self.fail_msg, str(e)

        # Placeholder for demonstration
        texts = [m["value"] for m in inputs if m["type"] == "text"]
        prompt_preview = " ".join(texts)[:80]
        answer = f"[MyAPIVLM] Response to: {prompt_preview}..."
        log = "placeholder_log"
        return 0, answer, log
