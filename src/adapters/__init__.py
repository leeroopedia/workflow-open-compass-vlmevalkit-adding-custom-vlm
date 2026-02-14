"""Model adapter base classes and utilities.

This module provides the abstract base classes that all custom VLM adapters
must implement to integrate with VLMEvalKit.
"""

from .local_model_base import LocalModelBase
from .api_model_base import APIModelBase

__all__ = ["LocalModelBase", "APIModelBase"]
