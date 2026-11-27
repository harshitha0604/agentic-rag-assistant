# Agentic RAG Assistant

Chat with your own PDFs and notes. A **LangGraph** agent retrieves relevant chunks from a
**Chroma** vector database, **checks whether they actually answer the question**, rewrites the
query and searches again when they don't, and answers with **source citations** using a local
LLM served by **Ollama**. Embeddings come from **Hugging Face** `all-MiniLM-L6-v2`. Everything
runs locally — no API keys — and the whole stack is packaged with **Docker Compose**.
![Answer with citations](answer.png)
![Agent steps](agent-steps.png)


```
question ─► retrieve ─► grade chunks ─┬─ relevant ─────────────► generate answer + citations
              ▲                       ├─ none, retries left ──► rewrite query ─┐
              └───────────────────────┼────────────────────────────────────────┘
                                      └─ none, no retries ────► "not in documents"
```

## Tech stack
Python · LangChain · LangGraph · ChromaDB (vector DB) · Hugging Face sentence-transformers ·
Ollama (Llama 3.2) · Streamlit · Docker · pytest

## Run it locally

**1. Install Ollama** from https://ollama.com and pull a model:
```bash
ollama pull llama3.2
```

**2. Set up Python (3.10+):**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**3. Index your documents** (put PDFs / .txt / .md files in `data/sample_docs/`):
```bash
python -m rag_assistant.ingest --reset
```
The first run downloads the embedding model (~90 MB).

**4. Chat:**
```bash
streamlit run app.py              # web UI at http://localhost:8501
python -m rag_assistant.cli       # or in the terminal
```

Try: *"What CGPA do I need for placements?"* or *"What is the capital of France?"* (watch the
agent rewrite the query, then admit it can't find the answer instead of guessing).

## Run with Docker
```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.2   # first time only
```
Open http://localhost:8501.

## Tests
```bash
pytest -q
```
The tests use a fake LLM and fake embeddings, so they run in seconds without Ollama. They check
ingestion, the happy path (answer with citations), and the corrective loop (rewrite → fallback).

## Configuration
All settings live in `rag_assistant/config.py` and can be overridden with environment variables,
e.g. `OLLAMA_MODEL=mistral`, `TOP_K=6`, `CHUNK_SIZE=1000`, `MAX_REWRITES=1`.

## Project layout
```
rag_assistant/
  config.py   settings + model factories (HF embeddings, Ollama LLM)
  ingest.py   load → split → embed → store in Chroma
  graph.py    the LangGraph agent (retrieve, grade, rewrite, generate, fallback)
  cli.py      terminal chat
app.py        Streamlit chat UI
tests/        pytest suite with fakes
```
