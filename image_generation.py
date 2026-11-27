"""Local text-to-image generation for contradiction-aware RAG results.

The diffusion model is loaded only when image generation is requested. Set
RAG_IMAGE_MODEL to use a different Hugging Face text-to-image model.
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from uuid import uuid4

from crag import Result

DEFAULT_MODEL = "stabilityai/sd-turbo"
OUTPUT_DIR = Path(__file__).with_name("generated_images")
_pipeline = None
_pipeline_model: str | None = None
_pipeline_lock = threading.Lock()


def build_image_prompt(result: Result) -> str:
    """Build an illustration prompt from the RAG answer and its supporting passages."""
    if not result.hits:
        raise ValueError("There are no retrieved passages to illustrate.")

    evidence = []
    seen: set[int] = set()
    for passage, _score in result.hits:
        if passage.pid not in seen:
            evidence.append(passage.text)
            seen.add(passage.pid)
        if len(evidence) == 4:
            break

    disputes = []
    answer_points = []
    for dispute in result.disputes:
        if not dispute.resolved:
            disputes.extend(
                f"One source says: {dispute.top.text} Another source says: {other.text}"
                for other, _conflict in dispute.dissent
            )
            answer_points.extend(
                [dispute.top.text, *(other.text for other, _conflict in dispute.dissent)]
            )
        else:
            disputes.extend(
                f"Preferred statement: {dispute.top.text} Disputed statement: {other.text}"
                for other, _conflict in dispute.dissent
            )
            answer_points.append(dispute.top.text)
    answer_points.extend(passage.text for passage in result.uncontested)
    if result.llm_answer:
        answer_points.insert(0, result.llm_answer.strip())
    if not answer_points:
        answer_points.extend(evidence)

    details = [
        "Create a clear, neutral educational illustration based only on the supplied RAG evidence.",
        "Do not add unsupported factual claims, labels, captions, numbers, or logos.",
        f"Question: {result.question}",
        f"Answer confidence: {result.confidence}.",
        "RAG answer: " + " | ".join(answer_points[:6]),
        "Supporting evidence: " + " | ".join(evidence),
    ]
    if disputes:
        details.append(
            "The sources disagree; show the competing ideas neutrally without implying "
            "that the illustration resolves the disagreement: " + " | ".join(disputes[:4])
        )
    return " ".join(details)


def _get_pipeline(model_id: str):
    global _pipeline, _pipeline_model

    try:
        import torch
        from diffusers import AutoPipelineForText2Image
    except ImportError as exc:
        raise RuntimeError(
            "Image generation requires the optional packages. Install them in this "
            "environment with `python -m pip install -r requirements-image.txt`."
        ) from exc

    if _pipeline is not None and _pipeline_model == model_id:
        return _pipeline, torch

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        pipeline = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            use_safetensors=True,
        )
        if torch.cuda.is_available():
            pipeline.enable_model_cpu_offload()
        else:
            pipeline.to("cpu")
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        raise RuntimeError(
            f"Could not load image model '{model_id}': {exc}. Check model access, "
            "network connectivity, and available memory."
        ) from exc

    _pipeline = pipeline
    _pipeline_model = model_id
    return _pipeline, torch


def generate_image(result: Result, output_dir: str | Path | None = None) -> str:
    """Generate an image from a RAG result and return the saved PNG path."""
    model_id = os.environ.get("RAG_IMAGE_MODEL", DEFAULT_MODEL)
    prompt = build_image_prompt(result)
    target_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_question = re.sub(r"[^a-zA-Z0-9]+", "-", result.question).strip("-").lower()[:48]
    output_path = target_dir / f"rag-{safe_question or 'answer'}-{uuid4().hex[:8]}.png"

    with _pipeline_lock:
        pipeline, _torch = _get_pipeline(model_id)
        try:
            generated = pipeline(
                prompt=prompt,
                width=512,
                height=512,
                num_inference_steps=1,
                guidance_scale=0.0,
            )
            generated.images[0].save(output_path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Image generation failed: {exc}") from exc

    return str(output_path)
