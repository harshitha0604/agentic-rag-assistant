"""Ingestion: load documents -> split into chunks -> embed -> store in Chroma.

Run:  python -m rag_assistant.ingest            (uses DOCS_DIR, default data/sample_docs)
      python -m rag_assistant.ingest --reset    (wipe the database first)
"""

import argparse
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_embeddings, settings

SUPPORTED = {".pdf", ".txt", ".md"}


def load_documents(docs_dir: str) -> list[Document]:
    """Read every supported file in docs_dir (recursively) into LangChain Documents."""
    docs: list[Document] = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader

            pages = PyPDFLoader(str(path)).load()  # one Document per page, metadata has "page"
            for p in pages:
                p.metadata["source"] = path.name
            docs.extend(pages)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
            docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Cut documents into overlapping chunks so each fits comfortably in the LLM prompt."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


def build_vectorstore(chunks: list[Document], embeddings=None, persist_dir: str | None = None) -> Chroma:
    """Embed chunks and save them in a Chroma collection."""
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings or get_embeddings(),
        collection_name=settings.collection,
        persist_directory=persist_dir if persist_dir is not None else settings.chroma_dir,
    )


def load_vectorstore(embeddings=None, persist_dir: str | None = None) -> Chroma:
    """Open the existing Chroma collection created by ingest."""
    return Chroma(
        collection_name=settings.collection,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_dir if persist_dir is not None else settings.chroma_dir,
    )


def reset_collection(persist_dir: str | None = None) -> None:
    """Empty the vector store by dropping its collection.

    We ask Chroma to drop the collection instead of deleting the folder, because on
    Windows the files may still be locked by a running app or by OneDrive sync.
    """
    import chromadb

    client = chromadb.PersistentClient(path=persist_dir if persist_dir is not None else settings.chroma_dir)
    try:
        client.delete_collection(settings.collection)
    except Exception:  # collection doesn't exist yet: nothing to reset
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Index documents into Chroma.")
    parser.add_argument("--docs", default=settings.docs_dir, help="folder with PDF/TXT/MD files")
    parser.add_argument("--reset", action="store_true", help="delete the existing database first")
    args = parser.parse_args()

    if args.reset:
        reset_collection()

    docs = load_documents(args.docs)
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md files found in {args.docs}")
    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print(f"Indexed {len(docs)} documents as {len(chunks)} chunks into '{settings.chroma_dir}'.")


if __name__ == "__main__":
    main()
