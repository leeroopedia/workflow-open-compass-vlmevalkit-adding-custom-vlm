#!/usr/bin/env python3
"""Generate VLMEvalKit registration code from config.

Reads the model configuration and produces the exact code snippets needed
to register your custom VLM in VLMEvalKit's config system.

Usage:
    python scripts/generate_registration.py
    python scripts/generate_registration.py --config config/model_config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registration.register_model import (
    ModelVariant,
    register_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file.

    Falls back to a built-in default if PyYAML is not installed.
    """
    try:
        import yaml

        with open(config_path) as f:
            return yaml.safe_load(f)
    except ImportError:
        logger.warning("PyYAML not installed. Using built-in defaults.")
        return {
            "model_family": "MyModel",
            "module_file": "my_model",
            "dict_name": "my_model_series",
            "variants": [
                {
                    "name": "MyModel-7B",
                    "class_name": "MyModelAdapter",
                    "model_path": "my-org/my-model-7b",
                    "extra_kwargs": {},
                }
            ],
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/model_config.yaml",
        help="Path to model config YAML (default: config/model_config.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    variants = [
        ModelVariant(
            name=v["name"],
            class_name=v["class_name"],
            model_path=v["model_path"],
            extra_kwargs=v.get("extra_kwargs", {}),
        )
        for v in config["variants"]
    ]

    output = register_model(
        variants=variants,
        dict_name=config.get("dict_name", "my_model_series"),
        module_file=config.get("module_file", "my_model"),
    )

    print()
    print(output)
    print()
    print("=" * 60)
    print("Copy the snippets above into the corresponding VLMEvalKit files.")
    print("=" * 60)


if __name__ == "__main__":
    main()
