# RAG Model Recommendations

## Environment

- Installed system RAM: 16 GB (approximately 15 GB available to Windows)
- Graphics memory: 4 GB (user-reported)
- Ollama models:
  - `llama3.2:3b`
  - `qwen2.5vl:3b`
- Hugging Face options shown in the UI:
  - `google/gemma-4-E2B-it`
  - `Qwen/Qwen3.8-27B`

## Recommendation

Use separate models for the two RAG roles:

| RAG role | Recommended model | Reason |
|---|---|---|
| Contradiction judge | `qwen2.5vl:3b` | Best local fit for strict JSON verdicts and instruction-following in a lightweight Ollama model |
| Answer-writing model | `llama3.2:3b` | More natural concise prose and a clearer attribution to the supplied evidence |

This gives the judge model a constrained classification task and the writer model a natural-language synthesis task.
Both are already installed in Ollama, so they avoid downloading large model files.

## Why not the other options

- `Qwen/Qwen3.8-27B`: A 27B-parameter model is far beyond 16 GB system RAM and 4 GB graphics memory for practical local inference. Its Hugging Face backend also loads the model without quantization. It should not be selected for this computer.
- 4 GB graphics memory can help run small quantized models, but does not make a 27B model practical. Ollama decides how much of each installed model can be offloaded to the GPU.
- `google/gemma-4-E2B-it`: This is the lightweight Hugging Face option, but it is not from the locally confirmed Ollama inventory and is less immediately reliable in this setup than the installed 3B Ollama models.
- `llama3.2:3b` as judge: It is usable, but a direct test showed weaker strict-JSON judgment than `qwen2.5vl:3b`.
- `qwen2.5vl:3b` as writer: A direct grounded-writing test produced only `14 days`, without clearly acknowledging the conflicting `30 days` evidence.

## Judge benchmark

A contradiction test asked both Ollama models to return JSON for:

- A: Deleted files are kept for 30 days.
- B: Deleted files are kept for 14 days.

`qwen2.5vl:3b` returned a valid, reasoned contradiction verdict.

`llama3.2:3b` returned the prompt's example fallback text instead of a substantive verdict. Therefore, it is not recommended as the judge without a more constrained prompt or retry validation.

## Writing benchmark

Both models were asked to answer `How long are deleted files kept?` from conflicting evidence stating 30 days and 14 days.

- `qwen2.5vl:3b`: returned only `14 days`.
- `llama3.2:3b`: returned a concise response attributing the 14-day value to Source B.

`llama3.2:3b` is the stronger writer for this app, although users should still favor answers that mention both conflicting values whenever both sources are relevant.

