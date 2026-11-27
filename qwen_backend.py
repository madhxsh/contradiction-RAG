"""Local Transformers chat backend for Qwen multimodal language models."""
from __future__ import annotations

from functools import lru_cache

QWEN_MODEL_ID = "Qwen/Qwen3.8-27B"


@lru_cache(maxsize=1)
def _load_qwen(model_id: str = QWEN_MODEL_ID):
    try:
        from transformers import AutoProcessor, AutoModelForMultimodalLM
    except ImportError as exc:
        raise RuntimeError(
            "Qwen requires the Transformers and Accelerate packages. "
            "Install the project dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    try:
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map="auto",
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load Qwen model '{model_id}'. Check the model ID, Hugging Face "
            f"connectivity, access permissions, and available system/GPU memory: {exc}"
        ) from exc

    return processor, model


def qwen_chat(
    model_id: str = QWEN_MODEL_ID,
    json_mode: bool = False,
    max_new_tokens: int = 512,
):
    """Return a chat callable compatible with the RAG judge and answer generator."""

    def chat(messages: list[dict]) -> str:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Qwen requires PyTorch in the project environment.") from exc

        processor, model = _load_qwen(model_id)
        prompt_messages = list(messages)
        if json_mode:
            prompt_messages.insert(0, {
                "role": "system",
                "content": "Reply with valid JSON only. Do not use Markdown fences.",
            })

        try:
            inputs = processor.apply_chat_template(
                prompt_messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            input_length = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            return processor.decode(
                outputs[0][input_length:],
                skip_special_tokens=True,
            ).strip()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Qwen generation failed: {exc}") from exc

    return chat
