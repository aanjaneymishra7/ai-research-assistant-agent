from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool
from datetime import datetime
import wikipedia

# Fix for JSONDecodeError - Wikipedia sometimes rejects requests without a proper User-Agent
wikipedia.wikipedia.USER_AGENT = "MySearchAgent/1.0 (myemail@example.com)"

@tool
def save_to_file_tool(content: str, filename: str = None) -> str:
    """Useful for when you need to save the research paper to a text file. 
    Input should be the content of the research paper as a string, and an optional filename."""
    if filename is None:
        filename = f"research_paper_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(content) 
    return f"data successfully saved to {filename}"

search = DuckDuckGoSearchRun()
@tool
def search_tool(query: str) -> str:
    """search the web for relevant information to answer the user's query. Use this tool when you need to find information on the internet."""
    return search.run(query)

api_wrapper = WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=4000)
@tool
def wikipedia_tool(query: str) -> str:
    """useful for when you need to answer questions about people, places, or things."""
    try:
        return api_wrapper.run(query)
    except Exception as e:
        return f"Wikipedia lookup failed for '{query}': {e}"
    

# ---------- RAG: search the user's own documents (see rag/ and rag_cli.py) ----------
import os
_kb = None

def _knowledge_base():
    global _kb
    if _kb is None:
        from rag import KnowledgeBase
        from rag.store import DEFAULT_DB
        _kb = KnowledgeBase(os.getenv("RAG_DB", DEFAULT_DB))
    return _kb

@tool
def knowledge_base_tool(query: str) -> str:
    """Search the user's own ingested documents (PDF, TXT, Markdown) for passages relevant to the query.
    Use this FIRST for anything the user's documents may cover, and cite the returned sources."""
    try:
        kb = _knowledge_base()
        if kb.count() == 0:
            return "The knowledge base is empty. Add documents with: python rag_cli.py ingest <files or folders>"
        hits = kb.search(query, k=4)
    except Exception as e:
        return f"Knowledge base search failed: {e}"
    if not hits:
        return "No relevant passages found in the user's documents."
    return "\n\n".join(f"[{i}] {h.label} (similarity {h.score:.2f})\n{h.text}" for i, h in enumerate(hits, 1))
