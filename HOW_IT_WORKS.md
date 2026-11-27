# How it works — explained simply (read this before any interview!)

## 1. The problem RAG solves
An LLM only knows what it was trained on. It doesn't know *your* PDFs, and if you ask about them
it may confidently make things up ("hallucinate"). **RAG = Retrieval-Augmented Generation**:
first *retrieve* the relevant parts of your documents, then give them to the LLM so it *generates*
an answer from real text.

## 2. Ingestion (`ingest.py`) — done once, before chatting
1. **Load**: read every PDF/TXT/MD file. PDFs become one document per page (so we can cite pages).
2. **Split (chunking)**: cut text into ~800-character pieces with 120 characters of overlap.
   *Why?* An LLM prompt can't hold a whole book, and smaller pieces make search more precise.
   Overlap stops a sentence that sits on a boundary from being lost.
3. **Embed**: a Hugging Face model (`all-MiniLM-L6-v2`) turns each chunk into a list of 384
   numbers (a vector). Texts with similar *meaning* get vectors that point in similar directions.
4. **Store**: vectors + text + metadata (file name, page) are saved in **Chroma**, a vector database.

## 3. Answering (`graph.py`) — the agent
The agent is a **LangGraph** state graph: a set of steps (nodes) connected by arrows (edges),
sharing one "state" dictionary (question, retrieved docs, answer, …).

| Node | What it does |
|---|---|
| `retrieve` | Embeds the question and asks Chroma for the 4 most similar chunks (cosine similarity). |
| `grade_documents` | Asks the LLM, for each chunk, "does this help answer the question? yes/no". Keeps only the yes ones. |
| *router* | If some chunks are relevant → `generate`. If none, and we've rewritten fewer than 2 times → `rewrite_query`. Otherwise → `fallback`. |
| `rewrite_query` | Asks the LLM to turn the question into a better search query, then loops back to `retrieve`. |
| `generate` | Puts the relevant chunks into the prompt, numbered [1], [2]…, and tells the LLM to answer **only** from them and cite the numbers. |
| `fallback` | Honestly says the answer isn't in the documents. |

**Why "agentic"?** Plain RAG is a fixed pipeline: retrieve → answer. Here the system *decides*
what to do next based on what it observes (grading result), and can loop. This pattern is called
**corrective RAG**. It reduces hallucinations because the LLM never answers from irrelevant chunks.

## 4. Other pieces
- **Ollama** runs the LLM (Llama 3.2) locally on your machine — free and private.
- **Streamlit** gives a chat web page; it also shows the agent's path ("retrieve → grade → generate").
- **Docker Compose** starts two containers: Ollama and the app, so anyone can run it with one command.
- **Tests** replace the LLM and embeddings with fakes, so the logic is tested without a GPU or internet.

## 5. Likely interview questions (practise answering these out loud)
1. *What is RAG and why use it instead of fine-tuning?* — Fine-tuning changes model weights (costly,
   slow to update); RAG just updates the documents in the database and always cites sources.
2. *What is an embedding?* — A vector of numbers representing meaning; similar meaning → close vectors.
3. *How did you choose chunk size?* — Trade-off: small chunks are precise but lose context; large
   ones carry context but add noise and cost. 800/120 worked well for my documents; it's configurable.
4. *What does LangGraph add over LangChain?* — LangChain gives building blocks (prompts, retrievers,
   models); LangGraph lets you build stateful flows with branches and loops — needed for agents.
5. *How do you stop hallucination?* — Relevance grading, answer-only-from-context prompt,
   citations, and a fallback answer when nothing relevant is found.
6. *What would you improve next?* — Hybrid search (keyword + vector), a re-ranker model,
   streaming responses, evaluation with a test set of questions (e.g. RAGAS), or a knowledge
   graph (Neo4j) for questions about relationships between entities.
