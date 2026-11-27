"""Tests the Ollama code paths against a MOCK Ollama server (no real model involved).

Run with `python test_ollama.py` (or pytest).
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from crag import build_rag, list_ollama_models, load_corpus, resolve_model

CORPUS = Path(__file__).with_name("sample_docs.json")
STOP = {"the", "a", "an", "of", "is", "are", "for", "in", "at", "to", "per", "and", "within", "before"}


class Mock(BaseHTTPRequestHandler):
    always_no = False

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "llama3.1:8b"}, {"name": "qwen2.5:7b"}]})
        else:
            self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        if body.get("format") == "json":                      # judge request
            a = re.search(r"^A: (.*)$", prompt, re.M).group(1).lower()
            b = re.search(r"^B: (.*)$", prompt, re.M).group(1).lower()
            shared = (set(re.findall(r"[a-z]+", a)) & set(re.findall(r"[a-z]+", b))) - STOP
            differs = re.findall(r"\d+", a) != re.findall(r"\d+", b) or (" not " in a) != (" not " in b)
            yes = (not Mock.always_no) and len(shared) >= 3 and differs
            self._send({"message": {"content": json.dumps(
                {"contradiction": yes, "confidence": 0.9, "reason": "mock verdict"})}})
        else:                                                 # answer request
            self._send({"message": {"content": "MOCK ANSWER"}})


def _server():
    srv = HTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_list_and_resolve_models():
    srv, url = _server()
    try:
        assert list_ollama_models(url) == ["llama3.1:8b", "qwen2.5:7b"]
        assert resolve_model("qwen2.5", url) == "qwen2.5:7b"
        assert resolve_model("llama3.1:8b", url) == "llama3.1:8b"
        try:
            resolve_model("mistral", url)
            assert False, "should have raised"
        except RuntimeError as e:
            assert "not installed" in str(e) and "qwen2.5:7b" in str(e)
    finally:
        srv.shutdown()


def test_llm_judge_and_answer_end_to_end():
    srv, url = _server()
    Mock.always_no = False
    try:
        rag = build_rag(load_corpus(CORPUS), answer_model="llama3.1", judge_model="qwen2.5", host=url)
        r = rag.ask("How much does Pro cost?")
        assert r.llm_answer == "MOCK ANSWER"
        d = r.disputes[0]
        assert "$25" in d.top.text
        assert d.dissent and all(c.kind == "llm" for _, c in d.dissent)
        assert "MOCK ANSWER" in rag.render(r)
    finally:
        srv.shutdown()


def test_judge_can_veto_rule_hits():
    srv, url = _server()
    Mock.always_no = True
    try:
        r = build_rag(load_corpus(CORPUS), judge_model="qwen2.5", host=url).ask("How much does Pro cost?")
        assert not r.disputes and r.confidence == "high"
    finally:
        Mock.always_no = False
        srv.shutdown()


def test_judge_budget_limits_calls():
    srv, url = _server()
    try:
        rag = build_rag(load_corpus(CORPUS), judge_model="qwen2.5", host=url, judge_budget=2)
        rag.ask("How much does Pro cost?")
        assert rag.detector.judge.calls <= 2
    finally:
        srv.shutdown()


def test_unreachable_ollama_gives_clear_error():
    try:
        build_rag(load_corpus(CORPUS), judge_model="qwen2.5", host="http://127.0.0.1:9")
        assert False, "should have raised"
    except RuntimeError as e:
        assert "Cannot reach Ollama" in str(e)


def test_llm_failure_keeps_extractive_answer():
    srv, url = _server()
    try:
        rag = build_rag(load_corpus(CORPUS), answer_model="llama3.1", host=url)
        srv.shutdown()
        srv.server_close()                       # server goes away after the models were resolved
        r = rag.ask("How much does Pro cost?")
        assert r.llm_answer.startswith("(LLM answer unavailable")
        assert r.disputes                        # rule-based answer still produced
    finally:
        pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
