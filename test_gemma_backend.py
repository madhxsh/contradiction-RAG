import sys
import types
from pathlib import Path
from unittest.mock import patch

import gemma_backend
from crag import build_rag, load_corpus
from gemma_backend import GEMMA_MODEL_ID

SAMPLE = Path(__file__).with_name("sample_docs.json")


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.values[key[1]]
        if isinstance(key, slice):
            return self.values[key]
        return FakeTensor(self.values[key])


class FakeInputs(dict):
    def to(self, device):
        return self


def test_gemma_chat_formats_prompt_and_parses_assistant_text():
    class FakeProcessor:
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            self.template_kwargs = kwargs
            return FakeInputs(input_ids=FakeTensor([1, 2]))

        def decode(self, tokens, skip_special_tokens):
            assert tokens == [3, 4]
            assert skip_special_tokens is False
            return "assistant response"

        def parse_response(self, response, prefix):
            assert response == "assistant response"
            assert prefix.values == [1, 2]
            return {"role": "assistant", "content": "Gemma response"}

    class FakeModel:
        device = "cpu"

        def generate(self, **kwargs):
            self.generation_kwargs = kwargs
            return [FakeTensor([1, 2, 3, 4])]

    class FakeInferenceMode:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    processor = FakeProcessor()
    model = FakeModel()
    fake_torch = types.SimpleNamespace(inference_mode=FakeInferenceMode)
    with patch.object(gemma_backend, "_load_gemma", return_value=(processor, model)):
        with patch.dict(sys.modules, {"torch": fake_torch}):
            response = gemma_backend.gemma_chat(json_mode=True, max_new_tokens=192)([
                {"role": "user", "content": "Return a JSON verdict."}
            ])

    assert response == "Gemma response"
    assert processor.messages[0]["role"] == "system"
    assert processor.template_kwargs["enable_thinking"] is False
    assert model.generation_kwargs["max_new_tokens"] == 192


def test_gemma_can_be_selected_for_judge_and_answer_models():
    configured = []

    def fake_gemma_chat(model_id, json_mode=False, max_new_tokens=512):
        configured.append((model_id, json_mode, max_new_tokens))
        if json_mode:
            return lambda _messages: (
                '{"contradiction": false, "confidence": 0.9, "reason": "not a conflict"}'
            )
        return lambda _messages: "Gemma grounded answer"

    with patch("crag.gemma_chat", side_effect=fake_gemma_chat):
        rag = build_rag(
            load_corpus(SAMPLE),
            answer_model=GEMMA_MODEL_ID,
            judge_model=GEMMA_MODEL_ID,
            judge_budget=2,
        )
        result = rag.ask("How much does Pro cost?")

    assert result.llm_answer == "Gemma grounded answer"
    assert configured == [
        (GEMMA_MODEL_ID, True, 192),
        (GEMMA_MODEL_ID, False, 512),
    ]


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
