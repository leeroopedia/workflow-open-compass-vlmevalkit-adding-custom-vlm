"""Example: Local VLM adapter for VLMEvalKit.

This file demonstrates how to implement a local (GPU-based) VLM adapter
that can be dropped into ``vlmeval/vlm/`` for benchmark evaluation.

The example uses a HuggingFace transformers model, but you can adapt the
pattern for any framework (e.g., vLLM, TensorRT, custom code).

To use this in VLMEvalKit:
  1. Copy this file to ``vlmeval/vlm/my_local_vlm.py``
  2. Change the base class from ``LocalModelBase`` to ``BaseModel``
     (i.e., ``from .base import BaseModel``)
  3. Register in ``vlmeval/config.py`` (see registration/ module)
"""

from __future__ import annotations

import logging
import string
from typing import Any, Dict, List, Optional

import pandas as pd

# --- For standalone development, use the local base class ---
# When copying to VLMEvalKit, replace with:
#   from .base import BaseModel
#   from ..smp import listinstr
#   from ..dataset import DATASET_TYPE
from src.adapters.local_model_base import LocalModelBase

logger = logging.getLogger(__name__)


class MyLocalVLM(LocalModelBase):
    """Example local VLM adapter.

    Replace the implementation below with your model's actual loading
    and inference code.  The key contract is:

    - ``__init__``: Load model weights, tokenizer, processor.
    - ``generate_inner``: Accept standardized messages, return a string.
    - (Optional) ``use_custom_prompt`` / ``build_prompt``: Customize prompts.
    - (Optional) ``chat_inner``: Support multi-turn conversation.
    """

    # Set to True if your model can handle interleaved image+text sequences
    INTERLEAVE = False
    # Content types your model supports
    allowed_types = ["text", "image"]

    def __init__(self, model_path: str = "my-org/my-vlm-7b", **kwargs: Any) -> None:
        super().__init__()
        self.model_path = model_path
        logger.info("Loading model from %s", model_path)

        # =============================================
        # REPLACE THIS with your actual model loading:
        # =============================================
        # from transformers import AutoModelForCausalLM, AutoTokenizer
        # self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        # self.model = AutoModelForCausalLM.from_pretrained(
        #     model_path, device_map="cuda", trust_remote_code=True
        # ).eval()
        # torch.cuda.empty_cache()

        self.model = None  # Placeholder
        self.tokenizer = None  # Placeholder
        self.kwargs = kwargs

        logger.info("Model loaded successfully")

    def generate_inner(
        self, message: List[Dict[str, str]], dataset: Optional[str] = None
    ) -> str:
        """Convert VLMEvalKit messages to model input and run inference.

        Args:
            message: List of dicts with 'type' ('text'/'image') and 'value'.
                Example::
                    [
                        {"type": "image", "value": "/path/to/img.jpg"},
                        {"type": "text",  "value": "Describe this image."}
                    ]
            dataset: Optional benchmark name for dataset-specific behavior.

        Returns:
            The model's text prediction.
        """
        # For models that don't support interleaved input, use the helper
        # to extract a single (prompt, image_path) pair:
        prompt, image_path = self.message_to_promptimg(message, dataset=dataset)

        # =============================================
        # REPLACE THIS with your actual inference code:
        # =============================================
        # from PIL import Image
        # image = Image.open(image_path).convert("RGB")
        #
        # # Prepare model inputs (model-specific)
        # inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        #
        # # Run inference
        # with torch.no_grad():
        #     outputs = self.model.generate(**inputs, max_new_tokens=512)
        #
        # # Decode the output
        # response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # return response

        # Placeholder for demonstration
        response = f"[MyLocalVLM] Prompt: {prompt[:80]}..."
        if image_path:
            response += f" | Image: {image_path}"
        return response

    def use_custom_prompt(self, dataset: str) -> bool:
        """Enable custom prompt building for specific benchmarks.

        Override the default dataset prompt when your model benefits from
        a specific prompt format.

        Example: return True for MCQ datasets to add specific instructions.
        """
        # Uncomment and adapt for your model:
        # mcq_datasets = ["MMBench", "SEEDBench", "AI2D"]
        # return any(d in dataset for d in mcq_datasets)
        return False

    def build_prompt(
        self, line: pd.Series, dataset: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """Build a model-optimized prompt from a dataset row.

        Only called when ``use_custom_prompt(dataset)`` returns ``True``.

        Args:
            line: A pandas Series with columns like 'question', 'image',
                'hint', 'A', 'B', 'C', 'D' (for MCQ).
            dataset: Benchmark name.

        Returns:
            Message list for generate_inner().
        """
        # Access the image through VLMEvalKit's dump_image helper
        # tgt_path = self.dump_image(line, dataset)

        question = line["question"]

        # Build options string for MCQ datasets
        options = {}
        for letter in string.ascii_uppercase:
            if letter in line and not pd.isna(line[letter]):
                options[letter] = line[letter]

        prompt = ""
        if "hint" in line and not pd.isna(line.get("hint")):
            prompt += f"Hint: {line['hint']}\n"
        prompt += f"{question}\n"

        if options:
            prompt += "Options:\n"
            for key, value in options.items():
                prompt += f"  {key}. {value}\n"
            prompt += "\nPlease select the correct answer.\n"

        message = [{"type": "text", "value": prompt}]
        # Add images:
        # message.extend([{"type": "image", "value": p} for p in tgt_path])

        return message

    def chat_inner(
        self, messages: List[Dict[str, Any]], dataset: Optional[str] = None
    ) -> str:
        """Handle multi-turn conversation (optional).

        Args:
            messages: List of turns, each with 'role' and 'content'.
                Roles alternate user/assistant; last turn is always user.
            dataset: Benchmark name.

        Returns:
            Response string.
        """
        # =============================================
        # REPLACE with your model's chat implementation:
        # =============================================
        # Build conversation history in your model's format
        # history = []
        # for msg in messages[:-1]:
        #     if msg["role"] == "user":
        #         user_text = ...  # extract from msg["content"]
        #     elif msg["role"] == "assistant":
        #         assistant_text = ...  # extract from msg["content"]
        #         history.append((user_text, assistant_text))
        #
        # current_query = ...  # extract from messages[-1]["content"]
        # response, _ = self.model.chat(
        #     self.tokenizer, query=current_query, history=history
        # )
        # return response

        # Placeholder
        last_content = messages[-1].get("content", [])
        texts = [m["value"] for m in last_content if m.get("type") == "text"]
        return f"[MyLocalVLM Chat] Responding to: {' '.join(texts)[:80]}..."
