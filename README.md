# RAG from Scratch — README

This repository contains a small, open-source RAG (Retrieval-Augmented Generation) demo implemented in `rag_simple_from_scratch.ipynb`. The pipeline uses PyMuPDF for PDF ingestion, Sentence-Transformers for embeddings, ChromaDB as a persistent vector store, and a small transformers seq2seq model for answer generation.

---

## Quick setup

1. Create and activate a virtual environment (recommended):

   macOS / Linux (zsh):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   # or
   pip install sentence-transformers transformers chromadb pymupdf fpdf python-dotenv scikit-learn ipywidgets
   ```

3. Open the notebook and run cells in order:
   - `rag_simple_from_scratch.ipynb` — run from top to bottom in JupyterLab / Jupyter Notebook.

Notes:
- If you want a single-script run, see the example `rag_from_scratch.py` (if present).
- If you have a GPU, transformers will auto-detect and use it; otherwise models run on CPU (slower).

---

## Architecture overview

Simple linear RAG pipeline implemented in the notebook:

1. Data ingestion (PDFs) -> page-level text via PyMuPDF
2. Chunking (character-based overlapping chunks)
3. Embeddings (Sentence-Transformers)
4. Vector store (ChromaDB persistent collection)
5. Retrieval (query embedding -> nearest neighbors)
6. Generation (assemble context + seq2seq model)
7. Evaluation & tests

ASCII diagram:

```
Data (PDFs) -> [PyMuPDF] -> Pages -> [Chunker] -> Chunks -> [Embed] -> Vectors -> [ChromaDB]
                                                            ^
                                                            |
                                                Query -> [Embed] -> retrieve top-k -> [LLM] -> Answer
```

---

## RAG / LLM design decisions

- Chunking strategy
  - Character-based chunks with size 800 and overlap 100 (configurable). Chosen for simplicity and to avoid tokenizer dependency. Overlap preserves context across boundaries.

- Embedding model
  - `sentence-transformers/all-MiniLM-L6-v2` — compact and fast, good semantic retrieval for local use.

- Prompt structure
  - Simple template:
    ```text
    context: {context}

    question: {question}
    answer:
    ```
  - T5-small is not instruction-tuned; prompt is kept simple. Replace with instruction-tuned models for better results.

- Guardrails
  - `use_llm=False` returns retrieved chunks without generation.
  - Diagnostic and evaluation cells check for empty answers and compute cosine similarity to ground truth.
  - For production, add explicit hallucination checks and confidence thresholds.

---

## Key technical decisions and rationale

- Fully open-source, offline-capable components so the demo runs without external APIs.
- Character chunking for deterministic behavior and minimal dependencies.
- T5-small chosen to keep compute and memory low for testing; swap in larger models for quality.
- ChromaDB chosen for a lightweight persistent vector store with an easy Python API.

---

## How AI tools were used during development

An LLM-assisted workflow helped update imports, refactor the notebook to use open-source components, and generate helper utilities and README content.

---

## What I'd do differently with more time

- Use an instruction-tuned LLM (e.g., FLAN, instruction-tuned T5, or Llama-style models).
- Implement token-aware chunking and sentence boundary preservation.
- Add reranking, answer verification, and evidence extraction to reduce hallucinations.
- Add CI, unit tests, and containerization (Docker).
- Add multi-turn conversation memory and streaming responses.

---

## Running instructions (concise)

1. Create virtualenv and install dependencies (see Quick setup).
2. Start Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open and run `rag_simple_from_scratch.ipynb` (run full notebook). The last cell provides an interactive chat widget (if `ipywidgets` is installed) or console fallback.

Quick test commands:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install sentence-transformers transformers chromadb pymupdf fpdf python-dotenv scikit-learn ipywidgets
jupyter notebook rag_simple_from_scratch.ipynb
```

---

## Files of interest
- `rag_simple_from_scratch.ipynb` — main notebook implementing the pipeline
- `data/raw/` — place your PDFs here or use the sample PDFs created by the notebook
- `data/index/` — ChromaDB persistent store files

---

If you want, I can also add `requirements.txt`, a runnable Python script, or a Dockerfile. Tell me which you prefer.

