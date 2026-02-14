"""Validation utilities for testing custom VLM adapters.

Provides pre-integration checks that mirror what ``vlmutil check``
does inside VLMEvalKit.
"""

from .validate_adapter import validate_local_adapter, validate_api_adapter

__all__ = ["validate_local_adapter", "validate_api_adapter"]
