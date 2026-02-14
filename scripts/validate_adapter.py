#!/usr/bin/env python3
"""Validate a custom VLM adapter before VLMEvalKit integration.

Runs the same checks that ``vlmutil check <model>`` performs, but works
outside the VLMEvalKit installation.  This lets you verify your adapter
implementation before copying it into the VLMEvalKit repository.

Usage:
    python scripts/validate_adapter.py --type local
    python scripts/validate_adapter.py --type api
    python scripts/validate_adapter.py --type local --image /path/to/test.jpg
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--type",
        choices=["local", "api"],
        default="local",
        help="Adapter type to validate (default: local)",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Path to a test image for generation tests",
    )
    args = parser.parse_args()

    from src.validation import validate_local_adapter, validate_api_adapter

    if args.type == "local":
        logger.info("Validating local model adapter...")
        from examples.local_model.my_local_vlm import MyLocalVLM

        adapter = MyLocalVLM(model_path="my-org/my-vlm-7b")
        result = validate_local_adapter(adapter, image_path=args.image)
    else:
        logger.info("Validating API model adapter...")
        from examples.api_model.my_api_vlm import MyAPIVLM

        adapter = MyAPIVLM(model="my-vlm-api-v1")
        result = validate_api_adapter(adapter, image_path=args.image)

    print()
    print(result)
    print()

    if result.success:
        logger.info("All checks passed. Your adapter is ready for VLMEvalKit integration.")
    else:
        logger.error("Some checks failed. Fix the issues above before integrating.")
        sys.exit(1)


if __name__ == "__main__":
    main()
