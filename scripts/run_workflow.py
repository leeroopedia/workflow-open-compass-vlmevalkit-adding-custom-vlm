#!/usr/bin/env python3
"""End-to-end workflow runner for adding a custom VLM to VLMEvalKit.

Walks through all six steps of the integration workflow interactively,
generating the necessary code and validating each step.

Usage:
    python scripts/run_workflow.py
    python scripts/run_workflow.py --config config/model_config.yaml
    python scripts/run_workflow.py --step 5  # Start from a specific step
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registration.register_model import (
    ModelVariant,
    generate_config_entry,
    generate_init_import,
    generate_model_groups_addition,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DIVIDER = "=" * 70


def step_1_create_adapter() -> None:
    """Step 1: Create Model Adapter Class."""
    print(f"\n{DIVIDER}")
    print("STEP 1: Create Model Adapter Class")
    print(DIVIDER)
    print("""
Create a new Python file for your model adapter:

  For LOCAL models: vlmeval/vlm/my_model.py
  For API models:   vlmeval/api/my_model.py

Your class must inherit from the appropriate base class:

  Local:  from .base import BaseModel
  API:    from .base import BaseAPI

Key class attributes to set:
  - INTERLEAVE = True/False  (can model handle interleaved image+text?)
  - allowed_types = ['text', 'image']  (or include 'video')

See examples/ directory for complete starter templates:
  - examples/local_model/my_local_vlm.py  (local GPU model)
  - examples/api_model/my_api_vlm.py      (API-based model)
""")


def step_2_implement_generate_inner() -> None:
    """Step 2: Implement generate_inner Method."""
    print(f"\n{DIVIDER}")
    print("STEP 2: Implement generate_inner()")
    print(DIVIDER)
    print("""
This is the ONLY mandatory method. It receives standardized messages
and returns the model's prediction.

For LOCAL models:
    def generate_inner(self, message, dataset=None) -> str:
        # message = [{"type": "image", "value": "/path.jpg"},
        #            {"type": "text",  "value": "Describe this."}]
        # Convert to your model's input format, run inference
        return prediction_string

For API models:
    def generate_inner(self, inputs, **kwargs) -> Tuple[int, str, str]:
        # Same message format as input
        # Return (0, answer, log) on success
        # Return (non_zero, fail_msg, error_log) on failure
        return ret_code, answer, log

The base class calls this method inside generate(), which handles:
  - Input validation and normalization
  - Type checking against allowed_types
  - Retry logic (API models only)
""")


def step_3_custom_prompts() -> None:
    """Step 3: Implement Custom Prompt Building (Optional)."""
    print(f"\n{DIVIDER}")
    print("STEP 3: Implement Custom Prompt Building (Optional)")
    print(DIVIDER)
    print("""
If your model benefits from dataset-specific prompt formats:

    def use_custom_prompt(self, dataset: str) -> bool:
        # Return True for datasets where you want custom prompts
        if 'MCQ' in DATASET_TYPE(dataset):
            return True
        return False

    def build_prompt(self, line, dataset=None):
        # line is a pd.Series with columns: question, image, hint, A, B, C, D
        # Return a message list for generate_inner()
        question = line['question']
        options = {k: line[k] for k in 'ABCD' if k in line and not pd.isna(line[k])}
        prompt = f"{question}\\n" + "\\n".join(f"{k}. {v}" for k, v in options.items())
        tgt_path = self.dump_image(line, dataset)
        return [{"type": "image", "value": tgt_path[0]},
                {"type": "text", "value": prompt}]

If not implemented, VLMEvalKit uses the dataset's default prompt building.
Model-level build_prompt takes precedence over dataset-level build_prompt.
""")


def step_4_chat_support() -> None:
    """Step 4: Implement Multi-Turn Chat Support (Optional)."""
    print(f"\n{DIVIDER}")
    print("STEP 4: Implement Multi-Turn Chat Support (Optional)")
    print(DIVIDER)
    print("""
For multi-turn benchmarks (e.g., MMDU), implement chat_inner():

    def chat_inner(self, messages, dataset=None) -> str:
        # messages = [
        #   {"role": "user",      "content": [{"type":"text","value":"Hi"}]},
        #   {"role": "assistant", "content": [{"type":"text","value":"Hello!"}]},
        #   {"role": "user",      "content": [{"type":"image","value":"/path"},
        #                                     {"type":"text","value":"What's this?"}]},
        # ]
        # Last message is always from user
        # Build conversation history in your model's format
        # Return the response string

The base class chat() method:
  - Preprocesses message content
  - Calls chat_inner() with retry logic
  - Drops earliest messages if context window is exceeded
""")


def step_5_register(config: dict) -> None:
    """Step 5: Register Model in Config."""
    print(f"\n{DIVIDER}")
    print("STEP 5: Register Model in Config")
    print(DIVIDER)

    variants = [
        ModelVariant(
            name=v["name"],
            class_name=v["class_name"],
            model_path=v["model_path"],
            extra_kwargs=v.get("extra_kwargs", {}),
        )
        for v in config["variants"]
    ]
    dict_name = config.get("dict_name", "my_model_series")
    module_file = config.get("module_file", "my_model")
    class_names = list({v.class_name for v in variants})

    print("\n--- 5a. Add import to vlmeval/vlm/__init__.py ---\n")
    print(generate_init_import(module_file, class_names))

    print("\n--- 5b. Add dictionary to vlmeval/config.py ---\n")
    print(generate_config_entry(variants, dict_name))

    print("\n--- 5c. Add to model_groups list ---\n")
    print(generate_model_groups_addition(dict_name))
    print()


def step_6_validate() -> None:
    """Step 6: Validate and Test."""
    print(f"\n{DIVIDER}")
    print("STEP 6: Validate and Test")
    print(DIVIDER)
    print("""
After registering your model, validate the integration:

1. Quick check with vlmutil:
   $ python -m vlmeval.tools check MyModel-7B

   This loads the model and runs four test messages:
   - Single image + question (string format)
   - Single image + question (dict format)
   - Multi-image + question (string format, only if INTERLEAVE=True)
   - Multi-image + question (dict format, only if INTERLEAVE=True)

2. Run a small benchmark:
   $ python run.py --model MyModel-7B --data MMBench_DEV_EN_V11

3. Run pre-commit checks before submitting:
   $ pre-commit run --all-files

To validate your adapter locally (before VLMEvalKit integration):
   $ python scripts/validate_adapter.py --type local
""")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/model_config.yaml",
        help="Path to model config YAML",
    )
    parser.add_argument(
        "--step",
        type=int,
        choices=range(1, 7),
        default=1,
        help="Step to start from (default: 1)",
    )
    args = parser.parse_args()

    # Load config
    try:
        import yaml
        with open(args.config) as f:
            config = yaml.safe_load(f)
    except (ImportError, FileNotFoundError):
        config = {
            "dict_name": "my_model_series",
            "module_file": "my_model",
            "variants": [
                {
                    "name": "MyModel-7B",
                    "class_name": "MyModelAdapter",
                    "model_path": "my-org/my-model-7b",
                    "extra_kwargs": {},
                }
            ],
        }

    print(DIVIDER)
    print("VLMEvalKit Custom VLM Integration Workflow")
    print(DIVIDER)

    steps = [
        (1, step_1_create_adapter),
        (2, step_2_implement_generate_inner),
        (3, step_3_custom_prompts),
        (4, step_4_chat_support),
        (5, lambda: step_5_register(config)),
        (6, step_6_validate),
    ]

    for num, func in steps:
        if num >= args.step:
            func()

    print(f"\n{DIVIDER}")
    print("Workflow complete. Your custom VLM is ready for VLMEvalKit!")
    print(DIVIDER)


if __name__ == "__main__":
    main()
