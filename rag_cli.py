"""Command line for the RAG knowledge base.

  python rag_cli.py ingest docs/ notes.pdf      # add files or folders (PDF, TXT, MD)
  python rag_cli.py ask "What did Apollo 11 achieve?"
  python rag_cli.py search "Sputnik"            # show the retrieved chunks only (no LLM)
"""
import argparse
import os
import sys

from dotenv import load_dotenv

from rag import KnowledgeBase, answer_question
from rag.store import DEFAULT_DB


def main(argv=None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Ask questions about your own documents (RAG).")
    ap.add_argument("--db", default=os.getenv("RAG_DB", DEFAULT_DB), help="where the vector database is stored")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="add documents"); ing.add_argument("paths", nargs="+")
    ing.add_argument("--chunk-size", type=int, default=800); ing.add_argument("--overlap", type=int, default=120)
    for name in ("ask", "search"):
        p = sub.add_parser(name); p.add_argument("question"); p.add_argument("-k", type=int, default=4)
        p.add_argument("--min-score", type=float, default=0.3)
    a = ap.parse_args(argv)

    kb = KnowledgeBase(a.db)
    if a.cmd == "ingest":
        s = kb.ingest(a.paths, a.chunk_size, a.overlap)
        print(f"{s['chunks']} chunks: {s['added']} added, {s['skipped']} already stored. Total: {kb.count()}.")
    elif a.cmd == "search":
        hits = kb.search(a.question, k=a.k, min_score=a.min_score)
        if not hits:
            print("No relevant chunks found.")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] {h.label}  (similarity {h.score:.2f})\n{h.text[:400]}\n")
    else:
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), temperature=0)
        print(answer_question(a.question, kb, llm, k=a.k, min_score=a.min_score).render())
    return 0


if __name__ == "__main__":
    sys.exit(main())
