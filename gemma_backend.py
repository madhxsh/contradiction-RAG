"""Local Transformers chat backend for the Gemma multimodal language model."""
from __future__ import annotations

from functools import lru_cache

GEMMA_MODEL_ID = "google/gemma-4-E2B-it"


@lru_cache(maxsize=1)
def _load_gemma(model_id: str = GEMMA_MODEL_ID):
    try:
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Gemma requires the Transformers and Accelerate packages. "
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
            f"Could not load Gemma model '{model_id}': {exc}. Check Hugging Face "
            "connectivity and available system/GPU memory."
        ) from exc

    return processor, model


def gemma_chat(
    model_id: str = GEMMA_MODEL_ID,
    json_mode: bool = False,
    max_new_tokens: int = 512,
):
    """Return a chat callable compatible with the RAG judge and answer generator."""

    def chat(messages: list[dict]) -> str:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Gemma requires PyTorch in the project environment.") from exc

        processor, model = _load_gemma(model_id)
        prompt_messages = list(messages)
        if json_mode:
            prompt_messages.insert(0, {
                "role": "system",
                "content": "Reply with valid JSON only. Do not use Markdown fences.",
            })

        try:
            inputs = processor.apply_chat_template(
                prompt_messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            ).to(model.device)
            input_length = inputs["input_ids"].shape[-1]
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            decoded = processor.decode(
                outputs[0][input_length:],
                skip_special_tokens=False,
            )
            parsed = processor.parse_response(decoded, prefix=inputs["input_ids"])
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Gemma generation failed: {exc}") from exc

        content = parsed.get("content") if isinstance(parsed, dict) else None
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            text = "\n".join(
                part["text"] for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ).strip()
            if text:
                return text
        raise RuntimeError("Gemma returned no text response.")

    return chat
