# 🤖 AI Research Assistant Agent (with RAG)

A tool-calling research agent built with **LangChain** and **Anthropic Claude**. It researches a topic with web search and Wikipedia, structures the findings into a strict schema, and saves the report. It can also answer questions from **your own documents** using **retrieval-augmented generation (RAG)**: embeddings, a **Chroma vector database**, and grounded answers with citations.

## 🚀 Features

* **Autonomous research:** uses DuckDuckGo search and Wikipedia to look up information as needed.
* **RAG over your documents:** ingest PDFs, text and Markdown files; ask questions and get answers that cite the exact file (and page) they came from.
* **Agent + knowledge base:** the agent checks your documents first (`knowledge_base_tool`), then fills gaps from the web.
* **Strict schema outputs:** Pydantic parses the final answer into Topic, Summary, Sources and Tools used.
* **Report export:** saves research papers as timestamped text files.

## 🧠 How the RAG pipeline works

```
documents (PDF / TXT / MD)
   │  load  ─ one record per file, one per PDF page (keeps page numbers)
   ▼
chunks  ─ 800-character chunks with 120-character overlap (RecursiveCharacterTextSplitter)
   │  embed ─ BAAI/bge-small-en-v1.5 via FastEmbed (runs locally, no API key)
   ▼
Chroma vector DB (cosine similarity, stored in .rag_db/)
   │  retrieve ─ top-k most similar chunks, weak matches (< 0.3) dropped
   ▼
Claude ─ answers ONLY from the retrieved chunks and cites them as [1], [2] …
```

* **Grounded answers:** if nothing relevant is found, it says *"I couldn't find this in your documents."* without asking the model to guess.
* **Idempotent ingest:** each chunk has a stable id (hash of file, page and text), so re-ingesting a file adds nothing twice.
* **Prompt-injection guard:** document text is wrapped in `<source>` tags, treated as data, and can't close its own tag.

## ⚙️ Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then add your ANTHROPIC_API_KEY
```

## ▶️ Usage

```bash
# Add documents (files or whole folders)
python rag_cli.py ingest history_of_space_exploration.txt my_notes/ paper.pdf

# Ask a question answered from your documents, with sources
python rag_cli.py ask "What did Apollo 11 achieve?"

# See which chunks are retrieved (no LLM call)
python rag_cli.py search "Sputnik"

# Run the research agent (uses your documents + web + Wikipedia)
python main.py
```

The first ingest downloads the small embedding model (about 130 MB) once.

## ✅ Tests

```bash
pytest -q
```

Tests run offline: a simple word-based embedder stands in for the real model, the Chroma database is real, and a scripted chat model stands in for Claude. They cover loading, chunk overlap, duplicate-free ingest, persistence, ranking, the relevance threshold, grounded prompts with citations, prompt-injection stripping, and the agent tool.

## 🛠️ Tech Stack

* **Framework:** LangChain (core, Anthropic, Chroma, text splitters)
* **LLM:** Anthropic Claude
* **RAG:** FastEmbed embeddings, Chroma vector database, pypdf
* **Data validation:** Pydantic
* **Search tools:** DuckDuckGo, Wikipedia

## 📋 Project Structure

```
├── main.py            # research agent: prompt, tools, structured output
├── tools.py           # web search, Wikipedia, save-to-file, knowledge_base_tool (RAG)
├── rag/
│   ├── store.py       # load, chunk, embed, Chroma store, similarity search
│   └── qa.py          # grounded prompt with citations, answer_question()
├── rag_cli.py         # ingest / ask / search from the command line
├── tests/test_rag.py  # offline tests for the RAG pipeline
├── requirements.txt
└── .env.example       # copy to .env and add your API key (never commit .env)
```
