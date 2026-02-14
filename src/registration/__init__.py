"""Model registration utilities for VLMEvalKit.

This module provides helpers for registering a custom VLM adapter in
VLMEvalKit's ``supported_VLM`` configuration dictionary.
"""

from .register_model import register_model, generate_config_entry

__all__ = ["register_model", "generate_config_entry"]
