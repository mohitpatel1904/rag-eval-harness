# rag-eval-harness

An evaluation harness for a retrieval-augmented QA system that grades each step on its own: did retrieval find the right chunk, did the answer use it, and was the answer right.

I built a RAG teaching assistant over four Hindi probability lectures (Whisper large-v2 translated them to English, bge-m3 embeds the 820 transcript chunks). It answered about 85% of my test questions correctly, but I couldn't tell whether the other 15% failed because retrieval missed the right part of the lecture or because the LLM ignored what it was given. This repo is my attempt to answer that, and to keep the answer measurable as the pipeline changes.

## Constraints

Everything runs locally and for free. There are no API keys in this project, paid or free-tier. Models run through [Ollama](https://ollama.com) on one laptop:

- GPU: RTX 3050 Laptop, 6 GB VRAM
- RAM: 16 GB
- OS: Windows 11

So the generator is a 3B model (`llama3.2:3b`) that fits fully in VRAM, only one model is loaded at a time, and eval runs go one question after another.

## Setup

Install Ollama and pull the models:

```
ollama pull bge-m3
ollama pull llama3.2:3b
```

Then create the environment and check it:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\check_env.py
.venv\Scripts\pytest
```

`check_env.py` loads the chunks, embeds one sentence, times a short generation and prints whether the model sits fully on the GPU.

## Layout

```
rag/        retrieval, prompt building, generation
harness/    tracing, scorers, reports
data/       chunks.joblib (820 chunks with bge-m3 vectors), transcripts/
scripts/    entry points
tests/
runs/       trace files from each run (not committed)
```

## Plan

1. Setup: repo, environment, data, environment check (done)
2. Run the pipeline fully locally and write a trace line per question with every intermediate step
3. Golden set of 100+ questions, each labelled with the chunk(s) that hold the answer, including questions the lectures can't answer
4. A scorer for each step (retrieval recall@5 and MRR, grounding, answer correctness, refusal), plus a check of how often the local judge model agrees with hand labels
5. Failure report: every wrong answer assigned to one cause
6. Experiments, changing one thing at a time: chunk size, top-k, BM25 hybrid search, a reranker, model size
7. A GitHub Actions gate that fails a pull request when a step's score drops
8. Write-up of results

No results yet. They'll go here once there are some.

## License

MIT
