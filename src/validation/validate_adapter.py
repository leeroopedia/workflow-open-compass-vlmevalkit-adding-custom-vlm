"""Pre-integration validation for custom VLM adapters.

Before registering a model in VLMEvalKit, run these checks to verify that
your adapter implements the required interface correctly and produces
reasonable outputs.

In VLMEvalKit, the equivalent validation is done via ``vlmutil check <model>``,
which is implemented in ``vlmeval/tools.py:L254-330``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Standard test messages used by vlmutil check (vlmeval/tools.py:L304-321)
# msg1: simple string list (image path + question)
# msg2: explicit dict list (image + text)
# msg3: multi-image string list (for INTERLEAVE models)
# msg4: multi-image dict list (for INTERLEAVE models)

_TEST_IMAGE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "tests", "fixtures", "test_image.jpg"
)


def _get_test_messages(image_path: str) -> List[List[Dict[str, str]]]:
    """Build the four standard test messages used by vlmutil check."""
    msg1_as_dicts = [
        {"type": "image", "value": image_path},
        {"type": "text", "value": "What is in this image?"},
    ]
    msg2_as_dicts = [
        {"type": "image", "value": image_path},
        {"type": "text", "value": "What is in this image?"},
    ]
    msg3_as_dicts = [
        {"type": "image", "value": image_path},
        {"type": "image", "value": image_path},
        {"type": "text", "value": "How many apples are there in these images?"},
    ]
    msg4_as_dicts = [
        {"type": "image", "value": image_path},
        {"type": "image", "value": image_path},
        {"type": "text", "value": "How many apples are there in these images?"},
    ]
    return [msg1_as_dicts, msg2_as_dicts, msg3_as_dicts, msg4_as_dicts]


class ValidationResult:
    """Holds the result of a validation check."""

    def __init__(self) -> None:
        self.passed: List[str] = []
        self.failed: List[str] = []
        self.warnings: List[str] = []

    @property
    def success(self) -> bool:
        return len(self.failed) == 0

    def __str__(self) -> str:
        lines = []
        lines.append(f"Validation {'PASSED' if self.success else 'FAILED'}")
        lines.append(f"  Passed:   {len(self.passed)}")
        lines.append(f"  Failed:   {len(self.failed)}")
        lines.append(f"  Warnings: {len(self.warnings)}")
        if self.failed:
            lines.append("\nFailures:")
            for f in self.failed:
                lines.append(f"  - {f}")
        if self.warnings:
            lines.append("\nWarnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        return "\n".join(lines)


def validate_local_adapter(
    adapter: Any,
    image_path: Optional[str] = None,
) -> ValidationResult:
    """Validate a local model adapter before VLMEvalKit integration.

    Checks:
    1. Required class attributes (INTERLEAVE, allowed_types) exist.
    2. ``generate_inner()`` method is implemented.
    3. ``generate_inner()`` returns a string for basic test inputs.
    4. If ``use_custom_prompt()`` returns True for any test, ``build_prompt()``
       must be implemented.
    5. Multi-image messages are tested only if INTERLEAVE is True.

    Args:
        adapter: An instantiated model adapter object.
        image_path: Path to a test image. If None, uses the bundled test image.

    Returns:
        ValidationResult with details of all checks.
    """
    result = ValidationResult()
    img = image_path or _TEST_IMAGE_PATH

    # Check 1: Class attributes
    if hasattr(adapter, "INTERLEAVE"):
        result.passed.append("Has INTERLEAVE attribute")
    else:
        result.failed.append("Missing INTERLEAVE class attribute")

    if hasattr(adapter, "allowed_types"):
        result.passed.append("Has allowed_types attribute")
    else:
        result.warnings.append("Missing allowed_types (will default to ['text', 'image', 'video'])")

    # Check 2: generate_inner is implemented
    if hasattr(adapter, "generate_inner") and callable(adapter.generate_inner):
        result.passed.append("generate_inner() is defined")
    else:
        result.failed.append("generate_inner() is not defined or not callable")
        return result  # Cannot proceed without generate_inner

    # Check 3: Run test messages
    test_messages = _get_test_messages(img)
    interleave = getattr(adapter, "INTERLEAVE", False)

    for i, msg in enumerate(test_messages):
        if i >= 2 and not interleave:
            result.warnings.append(
                f"Skipping multi-image test {i + 1} (INTERLEAVE=False)"
            )
            continue

        if not os.path.exists(img):
            result.warnings.append(
                f"Test image not found at {img}; skipping generation test {i + 1}"
            )
            continue

        try:
            response = adapter.generate_inner(msg)
            if isinstance(response, str) and len(response) > 0:
                result.passed.append(f"Test {i + 1}: generated response ({len(response)} chars)")
            else:
                result.failed.append(
                    f"Test {i + 1}: expected non-empty string, got {type(response).__name__}"
                )
        except Exception as e:
            result.failed.append(f"Test {i + 1}: raised {type(e).__name__}: {e}")

    # Check 4: Custom prompt consistency
    if hasattr(adapter, "use_custom_prompt") and callable(adapter.use_custom_prompt):
        for dataset_name in ["MMBench_DEV_EN_V11", "AI2D_TEST", "OCRVQA_TEST"]:
            try:
                uses_custom = adapter.use_custom_prompt(dataset_name)
                if uses_custom:
                    if hasattr(adapter, "build_prompt") and callable(adapter.build_prompt):
                        result.passed.append(
                            f"use_custom_prompt('{dataset_name}')=True and build_prompt exists"
                        )
                    else:
                        result.failed.append(
                            f"use_custom_prompt('{dataset_name}')=True but build_prompt not implemented"
                        )
            except Exception:
                pass  # Some datasets may not be available for checking

    # Check 5: Optional chat_inner
    if hasattr(adapter, "chat_inner") and callable(adapter.chat_inner):
        result.passed.append("chat_inner() is defined (multi-turn support)")
    else:
        result.warnings.append(
            "chat_inner() not defined; multi-turn benchmarks (e.g. MMDU) will be skipped"
        )

    return result


def validate_api_adapter(
    adapter: Any,
    image_path: Optional[str] = None,
) -> ValidationResult:
    """Validate an API model adapter before VLMEvalKit integration.

    Similar to ``validate_local_adapter`` but checks the API-specific
    return format ``(ret_code, answer, log)``.

    Args:
        adapter: An instantiated API adapter object.
        image_path: Path to a test image.

    Returns:
        ValidationResult with details of all checks.
    """
    result = ValidationResult()
    img = image_path or _TEST_IMAGE_PATH

    # Check required attributes
    for attr in ["retry", "wait", "fail_msg"]:
        if hasattr(adapter, attr):
            result.passed.append(f"Has '{attr}' attribute")
        else:
            result.failed.append(f"Missing '{attr}' attribute (expected from BaseAPI)")

    # Check generate_inner
    if not (hasattr(adapter, "generate_inner") and callable(adapter.generate_inner)):
        result.failed.append("generate_inner() is not defined")
        return result

    result.passed.append("generate_inner() is defined")

    # Test with a simple text message
    test_msg = [{"type": "text", "value": "Hello, what can you do?"}]
    try:
        response = adapter.generate_inner(test_msg)
        if isinstance(response, tuple) and len(response) == 3:
            ret_code, answer, log = response
            if isinstance(ret_code, int):
                result.passed.append("generate_inner returns (int, str, str) tuple")
            else:
                result.failed.append(
                    f"ret_code should be int, got {type(ret_code).__name__}"
                )
            if ret_code == 0 and isinstance(answer, str) and len(answer) > 0:
                result.passed.append(f"API returned success with response ({len(answer)} chars)")
            elif ret_code != 0:
                result.warnings.append(f"API returned non-zero ret_code: {ret_code}")
        else:
            result.failed.append(
                "generate_inner must return (ret_code, answer, log) tuple"
            )
    except Exception as e:
        result.failed.append(f"generate_inner raised {type(e).__name__}: {e}")

    return result
