from unittest.mock import patch

from crag import build_rag, load_corpus
from qwen_backend import QWEN_MODEL_ID


SAMPLE = "sample_docs.json"


def test_qwen_can_be_selected_for_judge_and_answer_models():
    configured = []

    def fake_qwen_chat(model_id, json_mode=False, max_new_tokens=512):
        configured.append((model_id, json_mode, max_new_tokens))
        if json_mode:
            return lambda _messages: (
                '{"contradiction": false, "confidence": 0.9, "reason": "not a conflict"}'
            )
        return lambda _messages: "Qwen grounded answer"

    with patch("crag.qwen_chat", side_effect=fake_qwen_chat):
        rag = build_rag(
            load_corpus(SAMPLE),
            answer_model=QWEN_MODEL_ID,
            judge_model=QWEN_MODEL_ID,
            judge_budget=2,
        )
        result = rag.ask("How much does Pro cost?")

    assert result.llm_answer == "Qwen grounded answer"
    assert configured == [
        (QWEN_MODEL_ID, True, 192),
        (QWEN_MODEL_ID, False, 512),
    ]
