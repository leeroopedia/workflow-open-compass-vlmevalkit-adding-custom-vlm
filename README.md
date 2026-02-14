# Adding a Custom VLM to VLMEvalKit

> Integrate any Vision-Language Model into [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) for evaluation across 70+ image and video benchmarks.

## Overview

### What is this?

This repository provides a step-by-step workflow for adding support for a new Vision-Language Model (VLM) to [VLMEvalKit](https://github.com/open-compass/VLMEvalKit), the OpenCompass evaluation toolkit. It includes template adapters, registration code generators, and validation tools so you can integrate your model and evaluate it on dozens of benchmarks without writing per-benchmark code.

### Why use this?

VLMEvalKit supports 70+ benchmarks (MMBench, SEED, AI2D, OCRBench, etc.) but your model needs an adapter to work with the framework. Without this workflow, you would need to study the VLMEvalKit codebase, reverse-engineer the base class contracts, figure out the registration system, and manually test compatibility. This repository distills that process into a structured, six-step workflow with working examples.

### When to use this?

Use this workflow when you want to evaluate a VLM that is **not yet supported** by VLMEvalKit. You should have:

- Access to the model weights (for local models) or API credentials (for API models)
- An understanding of the model's input format (how it expects images and text)
- Basic Python class inheritance knowledge

**Example use cases:**
- Evaluating a newly released open-source VLM on standard benchmarks
- Adding your organization's proprietary VLM API to VLMEvalKit
- Comparing a fine-tuned model variant against baselines on multiple benchmarks

---

## Quick Start

### Prerequisites

- Python 3.10+
- [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) cloned locally
- GPU with sufficient VRAM for your model (local models only)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-open-compass-vlmevalkit-adding-custom-vlm.git
cd workflow-open-compass-vlmevalkit-adding-custom-vlm
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the interactive workflow guide (walks through all 6 steps)
python scripts/run_workflow.py

# Generate registration code for your model
python scripts/generate_registration.py --config config/model_config.yaml

# Validate your adapter before integration
python scripts/validate_adapter.py --type local
```

---

## Project Structure

```
workflow-open-compass-vlmevalkit-adding-custom-vlm/
├── README.md
├── requirements.txt
├── config/
│   └── model_config.yaml          # Model variant configuration
├── src/
│   ├── adapters/
│   │   ├── local_model_base.py    # BaseModel interface documentation
│   │   └── api_model_base.py      # BaseAPI interface documentation
│   ├── registration/
│   │   └── register_model.py      # Config code generator
│   └── validation/
│       └── validate_adapter.py    # Pre-integration checks
├── examples/
│   ├── local_model/
│   │   └── my_local_vlm.py        # Complete local adapter template
│   └── api_model/
│       └── my_api_vlm.py          # Complete API adapter template
├── scripts/
│   ├── run_workflow.py            # Interactive workflow runner
│   ├── generate_registration.py   # Generate config.py snippets
│   └── validate_adapter.py       # Adapter validation CLI
└── tests/
    ├── test_local_adapter.py
    ├── test_api_adapter.py
    └── test_registration.py
```

**Why this structure?** The workflow involves three distinct concerns — implementing an adapter, registering it, and validating it — which map to the `src/adapters/`, `src/registration/`, and `src/validation/` modules. The `examples/` directory separates local and API models since they have different base classes and return types. The `scripts/` directory provides entry points for each phase of the workflow.

---

## Configuration

Edit `config/model_config.yaml` to define your model variants:

```yaml
model_family: "MyModel"
module_file: "my_model"
dict_name: "my_model_series"

variants:
  - name: "MyModel-7B"
    class_name: "MyModelAdapter"
    model_path: "my-org/my-model-7b"
    extra_kwargs: {}

  - name: "MyModel-13B"
    class_name: "MyModelAdapter"
    model_path: "my-org/my-model-13b"
    extra_kwargs:
      max_new_tokens: 1024
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_family` | Human-readable name for the model family | Required |
| `module_file` | Python filename (without `.py`) in `vlmeval/vlm/` | Required |
| `dict_name` | Variable name for the config dict in `vlmeval/config.py` | Required |
| `variants[].name` | Model name used with `--model` flag in `run.py` | Required |
| `variants[].class_name` | Python class name of the adapter | Required |
| `variants[].model_path` | HuggingFace model ID or local path | Required |
| `variants[].extra_kwargs` | Additional constructor arguments | `{}` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow consists of six steps. Steps 3 and 4 are optional.

#### Step 1: Create Model Adapter Class

Create a Python file inheriting from the appropriate base class:

```python
# For local GPU models: vlmeval/vlm/my_model.py
from .base import BaseModel

class MyModelAdapter(BaseModel):
    INTERLEAVE = False  # True if model handles interleaved image+text
    allowed_types = ['text', 'image']

    def __init__(self, model_path='my-org/my-model-7b', **kwargs):
        super().__init__()
        # Load model, tokenizer, processor here
```

```python
# For API models: vlmeval/api/my_model.py
from .base import BaseAPI

class MyModelAdapter(BaseAPI):
    def __init__(self, model='my-api-v1', retry=10, **kwargs):
        super().__init__(retry=retry, **kwargs)
        # Configure API client here
```

#### Step 2: Implement generate_inner() (Required)

This is the only mandatory method. It converts VLMEvalKit's standardized message format into your model's expected input:

```python
def generate_inner(self, message, dataset=None):
    # message = [
    #     {"type": "image", "value": "/path/to/image.jpg"},
    #     {"type": "text",  "value": "What is shown in the image?"}
    # ]

    # Convert to your model's format and run inference
    prompt, image_path = self.message_to_promptimg(message, dataset)
    image = Image.open(image_path).convert('RGB')
    response = self.model.chat(self.tokenizer, query=prompt, image=image)
    return response  # str for local models
    # return (0, response, log)  # tuple for API models
```

#### Step 3: Implement Custom Prompt Building (Optional)

Override default prompt construction for specific benchmarks:

```python
def use_custom_prompt(self, dataset):
    return dataset in ['MMBench_DEV_EN_V11', 'SEEDBench_IMG']

def build_prompt(self, line, dataset=None):
    # Build model-optimized prompt from dataset row
    question = line['question']
    # ... format options, add instructions
    return [{"type": "image", "value": img_path},
            {"type": "text", "value": formatted_prompt}]
```

#### Step 4: Implement Multi-Turn Chat (Optional)

Enable evaluation on multi-turn benchmarks like MMDU:

```python
def chat_inner(self, messages, dataset=None):
    # messages = [{"role": "user"/"assistant", "content": [...]}, ...]
    history = self._build_history(messages[:-1])
    query = self._extract_query(messages[-1])
    response = self.model.chat(query=query, history=history)
    return response
```

#### Step 5: Register Model in Config

Run the generator to produce the exact code snippets:

```bash
python scripts/generate_registration.py --config config/model_config.yaml
```

This outputs three code blocks to paste into VLMEvalKit:
1. Import statement for `vlmeval/vlm/__init__.py`
2. Dictionary entry for `vlmeval/config.py`
3. Addition to the `model_groups` list

#### Step 6: Validate and Test

```bash
# Pre-integration validation (outside VLMEvalKit)
python scripts/validate_adapter.py --type local

# After integration, inside VLMEvalKit:
python -m vlmeval.tools check MyModel-7B

# Run a small benchmark
python run.py --model MyModel-7B --data MMBench_DEV_EN_V11
```

### Advanced Options

| Flag | Script | Description |
|------|--------|-------------|
| `--config PATH` | `run_workflow.py` | Custom config file path |
| `--step N` | `run_workflow.py` | Start from step N (1-6) |
| `--type {local,api}` | `validate_adapter.py` | Adapter type to validate |
| `--image PATH` | `validate_adapter.py` | Custom test image for validation |

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints. When contributing to VLMEvalKit, follow their pre-commit checks:

```bash
# Inside VLMEvalKit repository
pre-commit run --all-files
```

---

## References

- [VLMEvalKit Repository](https://github.com/open-compass/VLMEvalKit)
- [VLMEvalKit Development Guide](https://github.com/open-compass/VLMEvalKit/blob/main/docs/en/Development.md)
- [VLMEvalKit Supported Models](https://github.com/open-compass/VLMEvalKit#-supported-vlms)
- [VLMEvalKit Supported Benchmarks](https://github.com/open-compass/VLMEvalKit#-supported-benchmarks)

---

## License

This project is provided under the Apache 2.0 License, consistent with VLMEvalKit.
