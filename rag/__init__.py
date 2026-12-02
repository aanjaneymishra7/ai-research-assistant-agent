"""Retrieval-augmented generation (RAG) over your own documents.

Pipeline: load (PDF / TXT / Markdown) -> split into overlapping chunks -> embed -> store in Chroma
-> retrieve the closest chunks for a question -> answer with an LLM that may only use those chunks.
"""
from .store import KnowledgeBase, load_documents, split_documents
from .qa import answer_question, build_prompt, Answer

__all__ = ["KnowledgeBase", "load_documents", "split_documents", "answer_question", "build_prompt", "Answer"]
