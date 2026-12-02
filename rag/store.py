"""Document loading, chunking, embeddings and the Chroma vector store."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED = {".txt", ".md", ".pdf"}
DEFAULT_DB = ".rag_db"
DEFAULT_COLLECTION = "research_kb"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # small, free, runs locally (no API key)


def default_embeddings() -> Embeddings:
    """Local embeddings via FastEmbed (ONNX). Downloads the model once on first use."""
    from langchain_community.embeddings import FastEmbedEmbeddings
    return FastEmbedEmbeddings(model_name=DEFAULT_EMBED_MODEL)


def _files(paths: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)
        elif p.is_file() and p.suffix.lower() in SUPPORTED:
            out.append(p)
        elif not p.exists():
            raise FileNotFoundError(f"No such file or folder: {p}")
    return out


def load_documents(paths: Iterable[str | Path]) -> list[Document]:
    """Read PDF (one Document per page), TXT and Markdown files. Empty pages are skipped."""
    docs: list[Document] = []
    for f in _files(paths):
        if f.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            for i, page in enumerate(PdfReader(str(f)).pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append(Document(page_content=text, metadata={"source": f.name, "page": i}))
        else:
            text = f.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": f.name}))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    """Split into overlapping chunks so an answer that spans a boundary is still retrievable."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    for n, c in enumerate(chunks):
        c.metadata["chunk"] = n
    return chunks


def chunk_id(doc: Document) -> str:
    """Stable id from source + page + text, so re-ingesting the same file adds nothing twice."""
    key = f"{doc.metadata.get('source')}|{doc.metadata.get('page', '')}|{doc.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


@dataclass
class Hit:
    text: str
    source: str
    page: int | None
    score: float          # cosine similarity, 1.0 = identical meaning

    @property
    def label(self) -> str:
        return f"{self.source}, p. {self.page}" if self.page else self.source


class KnowledgeBase:
    """A persistent Chroma collection of embedded chunks."""

    def __init__(self, persist_dir: str | Path = DEFAULT_DB, embeddings: Embeddings | None = None,
                 collection: str = DEFAULT_COLLECTION):
        from langchain_chroma import Chroma
        self.store = Chroma(collection_name=collection, embedding_function=embeddings or default_embeddings(),
                            persist_directory=str(persist_dir), collection_metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.store._collection.count()

    def ingest(self, paths: Iterable[str | Path], chunk_size: int = 800, chunk_overlap: int = 120) -> dict:
        chunks = split_documents(load_documents(paths), chunk_size, chunk_overlap)
        ids = [chunk_id(c) for c in chunks]
        unique = {i: c for i, c in zip(ids, chunks)}          # same text twice in one batch -> once
        existing = set(self.store.get(ids=list(unique))["ids"]) if unique else set()
        new = {i: c for i, c in unique.items() if i not in existing}
        if new:
            self.store.add_documents(list(new.values()), ids=list(new))
        return {"chunks": len(chunks), "added": len(new), "skipped": len(chunks) - len(new)}

    def search(self, query: str, k: int = 4, min_score: float = 0.3) -> list[Hit]:
        """Top-k chunks by cosine similarity, dropping weak matches below min_score."""
        if not query.strip() or self.count() == 0:
            return []
        results = self.store.similarity_search_with_score(query, k=k)   # score = cosine distance
        hits = [Hit(d.page_content, d.metadata.get("source", "?"), d.metadata.get("page"), round(1 - dist, 4))
                for d, dist in results]
        return [h for h in hits if h.score >= min_score]
