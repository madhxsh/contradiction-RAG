import sys
import tempfile
import types
from datetime import date
from unittest.mock import patch

from PIL import Image

import image_generation
from crag import Conflict, Dispute, Passage, Result
from image_generation import build_image_prompt, generate_image


def _result(resolved: bool) -> Result:
    preferred = Passage(0, "policy_new", "New policy", "official", date(2025, 1, 1),
                        0.9, "The attendance requirement is 65 percent.")
    dissenting = Passage(1, "policy_old", "Old policy", "notice board", date(2024, 1, 1),
                        0.5, "The attendance requirement is 75 percent.")
    conflict = Conflict(preferred, dissenting, "numeric", 0.9, "different requirements")
    dispute = Dispute(
        members=[preferred, dissenting],
        credibility={0: 0.9, 1: 0.5},
        top=preferred,
        dissent=[(dissenting, conflict)],
        corroboration=[],
        margin=0.4,
        resolved=resolved,
        relevance=0.8,
    )
    return Result("What attendance is required?", [(preferred, 0.8)], [conflict], [dispute],
                  [], "medium" if resolved else "low")


def test_prompt_includes_rag_evidence_and_neutralizes_disagreement():
    prompt = build_image_prompt(_result(resolved=False))

    assert "What attendance is required?" in prompt
    assert "RAG answer: The attendance requirement is 65 percent." in prompt
    assert "The attendance requirement is 65 percent." in prompt
    assert "The attendance requirement is 75 percent." in prompt
    assert "show the competing ideas neutrally" in prompt


def test_prompt_rejects_empty_retrieval():
    result = Result("question", [], [], [], [], "none")
    try:
        build_image_prompt(result)
        assert False, "expected empty retrieval to be rejected"
    except ValueError as exc:
        assert "no retrieved passages" in str(exc)


def test_generate_image_saves_pipeline_output():
    class FakePipeline:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            assert model_id == image_generation.DEFAULT_MODEL
            return cls()

        def to(self, device):
            assert device == "cpu"

        def __call__(self, **kwargs):
            assert "RAG answer:" in kwargs["prompt"]
            return types.SimpleNamespace(images=[Image.new("RGB", (8, 8))])

    fake_torch = types.SimpleNamespace(
        float16="float16",
        float32="float32",
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    fake_diffusers = types.SimpleNamespace(
        AutoPipelineForText2Image=FakePipeline,
    )
    previous_pipeline = image_generation._pipeline
    previous_model = image_generation._pipeline_model
    try:
        image_generation._pipeline = None
        image_generation._pipeline_model = None
        with patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers}):
            with tempfile.TemporaryDirectory() as output_dir:
                path = generate_image(_result(resolved=True), output_dir)
                assert Image.open(path).size == (8, 8)
    finally:
        image_generation._pipeline = previous_pipeline
        image_generation._pipeline_model = previous_model


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
