"""The agent: a LangGraph state machine that does *corrective* RAG.

    retrieve -> grade_documents --(relevant chunks found)--> generate -> END
                     |
                     +--(none relevant, retries left)--> rewrite_query -> retrieve (loop)
                     |
                     +--(none relevant, no retries left)--> fallback -> END

Plain RAG always answers from whatever the retriever returns. This agent first
checks (grades) each retrieved chunk, and if nothing is relevant it rewrites the
question and searches again, instead of letting the LLM guess.
"""

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from .config import settings


class RAGState(TypedDict, total=False):
    question: str          # the user's original question (never changed)
    search_query: str      # what we actually search with (may be rewritten)
    documents: list[Document]
    relevant: list[Document]
    rewrites: int
    answer: str
    sources: list[str]
    steps: list[str]       # trace of the path the agent took, shown in the UI


GRADE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You check whether a document chunk helps answer a question. "
               "Reply with exactly one word: yes or no."),
    ("human", "Question: {question}\n\nChunk:\n{chunk}\n\nIs this chunk relevant?"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's question into a short, keyword-rich search query "
               "for a document search engine. Return only the query."),
    ("human", "{question}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer the question using ONLY the numbered context below. "
               "Cite sources like [1] or [2] after the sentences they support. "
               "If the context does not contain the answer, say you don't know.\n\n"
               "Context:\n{context}"),
    ("human", "{question}"),
])


def _text(msg) -> str:
    return msg.content if hasattr(msg, "content") else str(msg)


def build_graph(retriever, llm):
    """Wire the nodes together. `retriever` and `llm` are injected so tests can use fakes."""

    def retrieve(state: RAGState) -> RAGState:
        query = state.get("search_query") or state["question"]
        docs = retriever.invoke(query)
        return {"documents": docs, "steps": state.get("steps", []) + [f"retrieve: '{query}' -> {len(docs)} chunks"]}

    def grade_documents(state: RAGState) -> RAGState:
        relevant = []
        for d in state["documents"]:
            verdict = _text(llm.invoke(GRADE_PROMPT.format_messages(question=state["question"], chunk=d.page_content)))
            if verdict.strip().lower().startswith("yes"):
                relevant.append(d)
        step = f"grade: {len(relevant)}/{len(state['documents'])} relevant"
        return {"relevant": relevant, "steps": state["steps"] + [step]}

    def route_after_grading(state: RAGState) -> str:
        if state["relevant"]:
            return "generate"
        if state.get("rewrites", 0) < settings.max_rewrites:
            return "rewrite_query"
        return "fallback"

    def rewrite_query(state: RAGState) -> RAGState:
        new_q = _text(llm.invoke(REWRITE_PROMPT.format_messages(question=state["question"]))).strip()
        return {"search_query": new_q, "rewrites": state.get("rewrites", 0) + 1,
                "steps": state["steps"] + [f"rewrite: '{new_q}'"]}

    def generate(state: RAGState) -> RAGState:
        docs = state["relevant"]
        context = "\n\n".join(f"[{i}] ({d.metadata.get('source', '?')}"
                              + (f", p.{d.metadata['page'] + 1}" if "page" in d.metadata else "")
                              + f")\n{d.page_content}" for i, d in enumerate(docs, 1))
        answer = _text(llm.invoke(ANSWER_PROMPT.format_messages(context=context, question=state["question"])))
        sources = []
        for i, d in enumerate(docs, 1):
            label = d.metadata.get("source", "?")
            if "page" in d.metadata:
                label += f" p.{d.metadata['page'] + 1}"
            sources.append(f"[{i}] {label}")
        return {"answer": answer.strip(), "sources": sources, "steps": state["steps"] + ["generate"]}

    def fallback(state: RAGState) -> RAGState:
        return {"answer": "I couldn't find this in the indexed documents.", "sources": [],
                "steps": state["steps"] + ["fallback: nothing relevant found"]}

    g = StateGraph(RAGState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("generate", generate)
    g.add_node("fallback", fallback)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", route_after_grading,
                            {"generate": "generate", "rewrite_query": "rewrite_query", "fallback": "fallback"})
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("fallback", END)
    return g.compile()


def ask(app, question: str) -> RAGState:
    return app.invoke({"question": question, "rewrites": 0, "steps": []})


def default_app():
    """Build the agent with the real Chroma DB, HF embeddings and Ollama LLM."""
    from .config import get_llm
    from .ingest import load_vectorstore

    retriever = load_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})
    return build_graph(retriever, get_llm())
