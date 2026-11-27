"""Web UI for the contradiction RAG (Gradio).

Run:  python app.py        then open http://127.0.0.1:7860
Use from another laptop on the same Wi-Fi:
      Windows:  set GRADIO_SERVER_NAME=0.0.0.0   &  python app.py
      Mac/Linux: GRADIO_SERVER_NAME=0.0.0.0 python app.py
      then open http://<this-laptop-ip>:7860 on the other laptop.
"""
import os
from pathlib import Path

import gradio as gr

from crag import build_rag, list_ollama_models, load_corpus
from gemma_backend import GEMMA_MODEL_ID
from qwen_backend import QWEN_MODEL_ID

SAMPLE = Path(__file__).with_name("sample_docs.json")
NONE = "(none)"
OLLAMA_JUDGE_MODEL = "qwen2.5:7b"
OLLAMA_WRITER_MODEL = "llama3.1:8b"
_cache: dict = {}


def _model_choices(host):
    try:
        ollama_models = list_ollama_models(host or None)
    except RuntimeError:
        ollama_models = []
    return [NONE, GEMMA_MODEL_ID, QWEN_MODEL_ID,
            OLLAMA_JUDGE_MODEL, OLLAMA_WRITER_MODEL] + [
        model for model in ollama_models
        if model not in (GEMMA_MODEL_ID, QWEN_MODEL_ID,
                         OLLAMA_JUDGE_MODEL, OLLAMA_WRITER_MODEL)
    ]


def _get_rag(files, answer_model, judge_model, host):
    paths = tuple(files) if files else (str(SAMPLE),)
    key = (paths, answer_model, judge_model, host)
    if key not in _cache:
        if len(_cache) >= 8:
            _cache.pop(next(iter(_cache)))
        _cache[key] = build_rag(
            load_corpus(list(paths)),
            answer_model=None if answer_model in (None, "", NONE) else answer_model,
            judge_model=None if judge_model in (None, "", NONE) else judge_model,
            host=host or None,
            use_chroma=True,
        )
    return _cache[key]


def answer(question, files, host, judge_model, answer_model):
    if not question or not question.strip():
        return "Type a question first."
    try:
        rag = _get_rag(files, answer_model, judge_model, host)
        return rag.render(rag.ask(question.strip()))
    except (RuntimeError, ValueError, KeyError) as e:   # Ollama down, bad file, missing field
        return f"Error: {e}"


def refresh_models(host):
    choices = _model_choices(host)
    return (gr.Dropdown(choices=choices, value=NONE),
            gr.Dropdown(choices=choices, value=NONE))


with gr.Blocks(title="Contradiction RAG") as demo:
    gr.Markdown(
        "# Contradiction-aware RAG\n"
        "Finds passages that answer your question, detects where sources disagree, and resolves "
        "the conflict by source reliability and recency. With no files uploaded, the sample "
        "documents are used. JSON documents may include `source`, `date` and `reliability`."
    )
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(label="Your documents (.pdf, .json, .txt, .md)", file_count="multiple",
                            type="filepath", file_types=[".pdf", ".json", ".txt", ".md"])
            host = gr.Textbox(label="Ollama address",
                              value=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
            judge = gr.Dropdown(choices=[NONE, GEMMA_MODEL_ID, QWEN_MODEL_ID,
                                         OLLAMA_JUDGE_MODEL, OLLAMA_WRITER_MODEL],
                                value=NONE, allow_custom_value=True,
                                label="Contradiction judge model (Ollama, Gemma, or Qwen)")
            writer = gr.Dropdown(choices=[NONE, GEMMA_MODEL_ID, QWEN_MODEL_ID,
                                          OLLAMA_JUDGE_MODEL, OLLAMA_WRITER_MODEL],
                                 value=NONE, allow_custom_value=True,
                                 label="Answer-writing model (Ollama, Gemma, or Qwen)")
            refresh = gr.Button("Refresh model list")
        with gr.Column(scale=2):
            question = gr.Textbox(label="Question", lines=2,
                                  placeholder="How long are deleted files kept?")
            ask = gr.Button("Ask", variant="primary")
            out = gr.Textbox(label="Answer", lines=24)

    refresh.click(refresh_models, host, [judge, writer])
    demo.load(refresh_models, host, [judge, writer])
    inputs = [question, files, host, judge, writer]
    ask.click(answer, inputs, out)
    question.submit(answer, inputs, out)

if __name__ == "__main__":
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)
