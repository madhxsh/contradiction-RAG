# Contradiction-aware RAG

A RAG pipeline that notices when retrieved sources disagree, instead of blending them into one confident answer.

## Run

```
python crag.py --demo                          # 5 demo questions on sample_docs.json
python crag.py "How long are deleted files kept?"
python crag.py -i --corpus my_docs.json        # interactive
python crag.py "..." --json                    # machine-readable
python test_crag.py                            # 8 tests
```

Needs `numpy` and `scikit-learn`, plus `pypdf` for PDFs and `gradio` for the web page (`pip install -r requirements.txt`).

For tests:

```
python -m pip install -r requirements-test.txt
python -m pytest
```

To run the web app in Docker:

```
docker compose up --build
```

The containerized app also exposes `GET /health`.

Copy `.env.example` to `.env` for local environment overrides.

## How it works

1. **Retrieve** top-k sentences (TF-IDF with light stemming).
2. **Expand**: pull each hit's nearest neighbours so passages that *disagree* with a hit are found even if they match the question less well.
3. **Detect** conflicts between passages from different documents: numeric (same subject, different number/unit), negation, antonym, and optionally a neural NLI model.
4. **Resolve**: conflicting passages are grouped into disputes and ranked by `0.6 * reliability + 0.4 * recency`. If the winner doesn't lead by `--margin` (0.15) the dispute is reported as **unresolved**, with all sides shown.
5. **Answer**: the extractive answer shows the preferred statement, who corroborates it, who disagrees, and a confidence label (high / medium / low).

## Your own corpus

JSON list of documents (or a folder of `.txt`/`.md` files):

```json
[{"id": "policy_v2", "text": "...", "source": "official docs",
  "date": "2025-06-01", "reliability": 0.9}]
```

`reliability` (0-1) and `date` drive conflict resolution; the defaults are 0.5 and undated.

## Persistent ChromaDB retrieval

The web app uses ChromaDB for dense passage retrieval. The existing A.N.N. database is
kept in the `ann_memory` collection; RAG passages are stored separately in a
corpus-specific `rag_*` collection under `memory/vector_store`. This preserves existing
A.N.N. memories and avoids mixing them with uploaded documents. Repeated runs reuse
saved passage embeddings. The `all-MiniLM-L6-v2` embedding model downloads from Hugging
Face the first time Chroma retrieval is used.

The CLI keeps TF-IDF as its default; add `--chroma` to use the persistent ChromaDB
retriever:

```
python crag.py "What attendance is required?" --corpus college_demo --chroma
```

## Using PDFs (college documents)

```
python crag.py "What attendance is required?" --corpus college_demo          # a folder of PDFs
python crag.py "What is the exam fee?" --corpus circular1.pdf circular2.pdf   # or several files
python app.py                                                                 # upload PDFs in the browser
```

- Text is read page by page; answers cite the file and page (`exam_circular_2024-09-05, p.1`).
- Conflicts are only looked for **between different files**, so keep each circular / rulebook as its own PDF.
- **Date of each PDF** (this decides which document is newer), taken from: the file name (`circular_2024-09-05.pdf`, `notice_05-09-2024.pdf`), else a `Date: 5 September 2024` line on page 1, else the PDF's creation date. Dates like 05/09/2024 are read day-first.
- **Trust level.** All files start at reliability 0.5. To say that one source is more official than another, add a `meta.json` next to the PDFs (in the browser, upload it together with them):
  ```json
  {"circular_old.pdf": {"source": "notice board", "reliability": 0.4},
   "circular_new.pdf": {"source": "registrar office", "reliability": 0.9, "date": "2024-09-05"}}
  ```
- Page numbers and headers/footers repeated on every page are removed; hard-wrapped lines are re-joined; `Rs. 1,20,000` and `Dr.`/`No.` are handled.
- **Scanned PDFs** (photos of paper) have no text; you will get a clear error. Run OCR first (for example `ocrmypdf in.pdf out.pdf`).
- Tables are read as lines of text, so a conflict inside a table row may be missed. Passwords-protected PDFs are not supported.

## Optional backends

| Flag | Needs | Purpose |
|---|---|---|
| `--embed all-MiniLM-L6-v2` | `sentence-transformers` | dense retrieval (better paraphrase matching) |
| `--nli` | `transformers`, `torch` | neural contradiction scoring on top of the rules |
| `--ollama llama3.1` | running Ollama | LLM-written answer that is told about the contradictions |
| `--judge qwen2.5` | running Ollama | LLM decides whether two passages really contradict |

`--nli` and `--embed` were not run in the build environment. The Ollama paths were tested only against a mock Ollama server (`test_ollama.py`), not a real model.

## Local models (Ollama)

```
python crag.py --models                                   # list installed models
python crag.py "How much does Pro cost?" --judge qwen2.5 --ollama llama3.1
python app.py                                             # web UI with model dropdowns
```

Model names can be short (`qwen2.5` matches `qwen2.5:7b`). The judge looks at the pairs of passages that share enough vocabulary, at most `--judge-budget` (default 30) calls per question, and has the final say on those pairs; other pairs fall back to the rules. On a CPU-only laptop use a small model (about 3B parameters) for the judge, or lower the budget.

The model dropdowns also include `google/gemma-4-E2B-it` for either judging
contradictions or writing answers. Gemma is loaded locally through Transformers
the first time it is selected; its weights must be downloaded and it may use
system RAM as well as GPU memory. Gemma generates text responses, not images.

## Generate an image from a RAG answer

The web UI has an **Ask + generate image** button. It creates a neutral illustration
prompt from the retrieved passages and answer, then uses a local Diffusers model.
Source disagreements are included as competing statements; the image prompt asks
the model not to imply that the disagreement has been resolved.

For an NVIDIA GPU, install the CUDA 12.8 PyTorch wheel first, then the remaining
optional packages in the active environment:

```
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-image.txt
```

For CPU-only generation, install the regular CPU PyTorch wheel instead of the
CUDA-specific command:

```
python -m pip install torch
python -m pip install -r requirements-image.txt
```

The default model is `stabilityai/sd-turbo`; it is downloaded from Hugging Face the
first time image generation is requested. Set `RAG_IMAGE_MODEL` to use another
compatible Diffusers text-to-image model. Generated PNGs are saved in
`generated_images`. CPU generation is supported but can be slow; CUDA memory use
depends on the selected model and GPU. This feature uses a text-to-image diffusion
model, not Gemma, which is an image-understanding model.

## Known limits

- The rule-based detector catches explicit numeric, negation and antonym conflicts. Subtler contradictions (implied, multi-sentence, or requiring world knowledge) need `--nli`.
- Passages are single sentences by default; a claim spread over several sentences may be missed (try `--chunk 2`).
- Credibility weights (0.6 / 0.4, 1-year recency decay) are heuristics. Tune `RECENCY_TAU_DAYS` and the weights in `ContradictionRAG._disputes` for your domain.
