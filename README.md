# MedlinePlus RAG Comparison

Compare **Vanilla RAG** vs **Agentic RAG** for healthcare information retrieval using [MedlinePlus](https://medlineplus.gov).

---

## Complete First-Time Setup Guide

### Prerequisites

- **Python 3.10+** installed
- **uv** installed ([install guide](https://docs.astral.sh/uv/getting-started/installation/))
- **OpenAI API key** with credit (gpt-4o-mini costs ~$0.15/1M input tokens)

### Step-by-Step Setup

```powershell
# 1. Navigate to your project folder
cd C:\Users\MBAN2\OneDrive\Documents\Medline_Rag

# 2. Create .env file with your OpenAI API key
#    Create a file called .env (not .env.example) with this content:
#    OPENAI_API_KEY=sk-your-actual-key-here

# 3. Delete old .venv if it exists (clean start)
Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue

# 4. Install all dependencies
uv sync

# 5. Run the Streamlit app
uv run streamlit run app.py
```

The app opens at **http://localhost:8501**.

### What Gets Installed (and Why)

| Package | Purpose |
|---------|---------|
| `langchain` | Agent framework (`create_agent`) |
| `langchain-core` | Core abstractions (Documents, Prompts, Messages) |
| `langchain-openai` | OpenAI chat model integration |
| `langchain-community` | FAISS vector store wrapper |
| `langchain-huggingface` | HuggingFace embeddings wrapper |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` |
| `langgraph` | Runtime for `create_agent` (used under the hood) |
| `faiss-cpu` | Facebook AI Similarity Search - vector database |
| `sentence-transformers` | Embedding model (`all-MiniLM-L6-v2`) |
| `bs4` + `lxml` | HTML parsing for MedlinePlus scraping |
| `requests` | HTTP requests to MedlinePlus |
| `streamlit` | Web UI |
| `reportlab` | PDF report generation |
| `python-dotenv` | Load `.env` file |

### First Run Notes

- **First run will be slow** (~1-2 minutes) because `sentence-transformers/all-MiniLM-L6-v2` (80MB) downloads from HuggingFace automatically. This only happens once — it's cached after that.
- FAISS runs entirely **in-memory** — no external database to set up.
- The embedding model runs on **CPU** — no GPU required.

---

## Architecture

### Vanilla RAG (`vanilla_rag.py`)

```
User Question
    │
    ▼
Keyword Matching (pre-built map of ~90 health topics)
    │
    ▼
Scrape matched MedlinePlus pages (requests + bs4)
    │
    ▼
RecursiveCharacterTextSplitter (chunk_size=800)
    │
    ▼
HuggingFaceEmbeddings (all-MiniLM-L6-v2)
    │
    ▼
FAISS Vector Store (in-memory)
    │
    ▼
Similarity Search (top-4 chunks) ← Only these go to LLM!
    │
    ▼
ChatPromptTemplate | ChatOpenAI (LCEL chain)
    │
    ▼
Answer
```

### Agentic RAG (`agentic_rag.py`)

```
User Question
    │
    ▼
create_agent (LangChain) with 3 tools:
    ├── searchtopics     → searches MedlinePlus topic index
    ├── fetchpage        → fetches a specific MedlinePlus page
    └── searchencyclopedia → searches Medical Encyclopedia
    │
    ▼
Agent reasons step-by-step:
    "User asked about bipolar AND insomnia"
    → searchtopics("bipolar")
    → fetchpage(bipolar_url)
    → searchtopics("insomnia")
    → fetchpage(insomnia_url)
    → "I have enough info to answer"
    │
    ▼
Answer (synthesized by agent)
```

### PDF Report (`pdf_report.py`)
- Professional report using `reportlab`
- Includes question, answers, sources, retrieved content, disclaimer

### UI (`app.py`)
- Streamlit web interface
- Side-by-side comparison
- PDF download button

---

## How FAISS Works (Quick Primer)

FAISS (Facebook AI Similarity Search) is a library for fast nearest-neighbor search in high-dimensional vectors.

In this project:
1. **Text → Vectors**: Each text chunk is converted to a 384-dimensional vector using `all-MiniLM-L6-v2`
2. **Store**: FAISS stores all vectors in an in-memory index
3. **Search**: When you ask a question, your question is also converted to a vector, and FAISS finds the 4 most similar chunk vectors (cosine similarity)
4. **Result**: Those 4 chunks (not the entire scraped content) are sent to the LLM

This is what makes RAG token-efficient — you only send the relevant chunks, not everything.

---

## Token Efficiency ($2 Budget)

- Both systems use `gpt-4o-mini` (~$0.15/1M input tokens)
- **Vanilla RAG**: Only sends 4 retrieved chunks to the LLM (not full pages)
- **Agentic RAG**: Pages truncated to 2000 chars; agent limited to 4 page fetches
- Content is filtered to remove navigation, disclaimers, boilerplate

---

## File Structure

```
Medline_Rag/
├── pyproject.toml          # uv package management (NOT requirements.txt)
├── .env                    # Your OpenAI API key (create this yourself)
├── .env.example            # Template
├── medlineplus_rag/
│   └── __init__.py         # Empty (needed for uv/hatch build)
├── vanilla_rag.py          # Vanilla RAG (FAISS + embeddings + LCEL)
├── agentic_rag.py          # Agentic RAG (create_agent + tools)
├── pdf_report.py           # PDF report generator
├── app.py                  # Streamlit UI
└── README.md
```

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `uv sync` fails with hatchling error | Make sure `medlineplus_rag/__init__.py` exists |
| `ModuleNotFoundError: langchain.chains` | You're on LangChain v1.x — this project already uses the correct modern imports |
| `OPENAI_API_KEY not set` | Create `.env` file with `OPENAI_API_KEY=sk-...` |
| First run very slow | Normal — embedding model downloading (~80MB). Subsequent runs are fast |
| `faiss` import error | Make sure you installed `faiss-cpu` (not `faiss-gpu`) |