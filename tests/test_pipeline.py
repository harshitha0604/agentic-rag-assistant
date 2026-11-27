"""End-to-end tests with a fake LLM and fake embeddings (no Ollama / model download needed).

Run:  pytest -q
"""

import re

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag_assistant.graph import ask, build_graph
from rag_assistant.ingest import build_vectorstore, load_documents, split_documents


class KeywordEmbeddings(Embeddings):
    """Tiny bag-of-words embedding so similarity search behaves sensibly in tests."""

    VOCAB = ["cgpa", "backlog", "registration", "july", "internship", "stipend", "ppo",
             "interview", "barred", "offer", "dream", "august", "eligib"]

    def _vec(self, text):
        t = text.lower()
        v = [float(t.count(w)) for w in self.VOCAB]
        return v if any(v) else [0.01] * len(self.VOCAB)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def fake_llm(relevant_word: str | None):
    """Says 'yes' to chunks containing relevant_word, rewrites queries, and answers with a citation."""

    def respond(messages):
        system, human = messages[0].content, messages[-1].content
        if "one word: yes or no" in system:
            chunk = human.split("Chunk:")[1].lower()
            return AIMessage(content="yes" if relevant_word and relevant_word in chunk else "no")
        if "Rewrite" in system:
            return AIMessage(content="placement eligibility cgpa")
        ctx_ids = re.findall(r"\[(\d+)\]", system)
        return AIMessage(content=f"Answer based on the documents [{ctx_ids[0]}].")

    return RunnableLambda(respond)


POLICY_TEXT = """Eligibility: students with a CGPA of 6.5 or above and no active backlog may register.
A second offer is allowed only as a dream offer above 1.5 times the first CTC.
Registration opens on 1 July and closes on 31 July; late registration until 15 August.
Internships: a six-month internship needs a written PPO policy; stipend below 10,000 needs approval.
Students who miss an interview are barred from the next two drives."""


def make_docs_dir(tmp_path):
    """Tests use their own tiny document, so adding your own PDFs to data/ never breaks them."""
    d = tmp_path / "docs"
    d.mkdir()
    (d / "placement_policy.md").write_text(POLICY_TEXT, encoding="utf-8")
    return str(d)


def make_retriever(tmp_path):
    docs = load_documents(make_docs_dir(tmp_path))
    chunks = split_documents(docs)
    vs = build_vectorstore(chunks, embeddings=KeywordEmbeddings(), persist_dir=str(tmp_path / "db"))
    return vs.as_retriever(search_kwargs={"k": 3})


def test_ingest_splits_and_tags_sources(tmp_path):
    chunks = split_documents(load_documents(make_docs_dir(tmp_path)))
    assert chunks and all(c.metadata["source"] == "placement_policy.md" for c in chunks)


def test_happy_path_generates_with_sources(tmp_path):
    app = build_graph(make_retriever(tmp_path), fake_llm("cgpa"))
    result = ask(app, "What CGPA do I need for placements?")
    assert result["answer"].startswith("Answer based on the documents [1]")
    assert result["sources"] and "placement_policy.md" in result["sources"][0]
    assert result["steps"][-1] == "generate"


def test_no_relevant_docs_rewrites_then_falls_back(tmp_path):
    app = build_graph(make_retriever(tmp_path), fake_llm(None))
    result = ask(app, "What is the capital of France?")
    assert result["answer"].startswith("I couldn't find")
    assert sum(s.startswith("rewrite") for s in result["steps"]) == 2  # MAX_REWRITES
    assert result["steps"][-1].startswith("fallback")


def test_reset_empties_collection(tmp_path):
    from rag_assistant.ingest import load_vectorstore, reset_collection

    db = str(tmp_path / "db")
    chunks = split_documents(load_documents(make_docs_dir(tmp_path)))
    build_vectorstore(chunks, embeddings=KeywordEmbeddings(), persist_dir=db)
    reset_collection(db)
    build_vectorstore(chunks, embeddings=KeywordEmbeddings(), persist_dir=db)
    vs = load_vectorstore(embeddings=KeywordEmbeddings(), persist_dir=db)
    assert len(vs.get()["ids"]) == len(chunks)  # no duplicates after reset + re-index
