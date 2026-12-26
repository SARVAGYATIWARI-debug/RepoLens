# RepoLens

An agentic codebase intelligence platform that safely ingests public GitHub repositories, chunks source code via Tree-sitter AST parsing, indexes hybrid Dense + Sparse BM25 vectors in **Qdrant**, caches repositories and verified answers in **Redis**, and answers developer questions using a **LangGraph** tool-calling agent with **deterministic clickable line citations** and live SSE streaming.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Monaco + SSE UI"] -->|POST /ingest, /chat| API["FastAPI Backend"]
    API -->|Cache & Rate Limit| Redis["Redis (Repo / QA / Graph)"]
    API -->|Shallow Clone + LRU| Disk["Bounded LRU Disk Cache (15 repos)"]
    API -->|Tree-sitter AST + Embed| Qdrant["Qdrant (Dense + BM25 RRF)"]
    API -->|astream_events v2| Agent["LangGraph Agent (Max 5 iters)"]
    Agent -->|5 Scoped Tools| Disk
    Agent -->|Hybrid Search| Qdrant
    Agent -->|Dependency Graph| Redis
    Agent --> Verifier["Citation Verifier [[path:start-end]]"]
    Verifier --> UI
```

### Key Capabilities
- **Safe Repository Ingestion (Phase 1):** HTTPS `github.com` URL normalization, SSRF & credential rejection, Redis hourly IP rate limiting, GitHub REST API pre-checks (`<= 100 MB`, non-empty, public), shallow clone (`GIT_TERMINAL_PROMPT=0`, 45s timeout) into a bounded 15-repo LRU disk cache, `.gitignore`/symlink/binary/`@generated`/size filtering, and secret redaction before indexing.
- **AST-Aware Hybrid Indexing (Phase 2):** Tree-sitter parsing across Python, JavaScript/JSX, TypeScript/TSX, C/C++, Java, and Go; 150-line split preserving signatures/docstrings; contextual headers; batched dense embeddings (`EMBEDDING_DIM` configurable) + local `fastembed` (`Qdrant/bm25`) sparse vectors merged via Reciprocal Rank Fusion (RRF); and a bidirectional file dependency graph (`imports` + reverse-lookup `imported_by`).
- **LangGraph Agent & Citation Verifier (Phase 3):** Question router (fast overview vs. ReAct loop capped at 5 iterations), `MemorySaver` checkpointer keyed by `thread_id`, anti-prompt-injection system prompt, 5 repository-scoped `@tool` functions, deterministic `[[path:start-end]]` verification, and Redis QA caching.
- **Developer IDE Workspace (Phase 4):** 3-pane resizable desktop workspace (`Files | Source | Assistant`) + mobile tabs, read-only Monaco Editor with line highlights, `⌘K` Command Palette, live SSE `IngestModal`, collapsible `TraceAccordion`, clickable `CitationPill`s, and `MermaidBlock` diagrams with raw fallback.

---

## Tech Stack
- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic Settings, SSE (`StreamingResponse`)
- **Agent & LLMs:** LangGraph, LangChain Core, `langchain-google-genai` (`gemini-3.5-flash-lite` / `gemini-2.5-pro`)
- **Embeddings & Search:** OpenAI `text-embedding-3-large` (or Gemini embeddings), `fastembed` (`Qdrant/bm25`), Qdrant (Hybrid RRF)
- **Parsing & Caching:** Tree-sitter, `pathspec`, Redis
- **Frontend:** React, Vite, Tailwind CSS v4, `framer-motion`, `react-resizable-panels`, `@monaco-editor/react`, `react-markdown`, `remark-gfm`, `mermaid`, `lucide-react`, Axios, `fetch` `ReadableStream`
- **Infrastructure:** Docker Compose (Redis + Qdrant with persistent volumes)

---

## Quick Start

### 1. Start Infrastructure (Redis + Qdrant)
Ensure Docker Desktop (Windows) or Docker Engine + Compose plugin (Linux/macOS) is installed and running:
```bash
docker compose up -d
```

### 2. Configure Backend Environment
Copy `backend/.env.example` to `backend/.env` and fill in your API keys (never commit `.env`).
By default, `QDRANT_URL=local` uses embedded local disk storage (`backend/qdrant_data/`) so you don't need Docker or Qdrant Cloud to run Qdrant locally:
```env
GEMINI_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key
GITHUB_TOKEN=optional_github_pat
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=local
QDRANT_API_KEY=
QDRANT_LOCAL_PATH=./qdrant_data
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=1024
```

### 3. Run Backend (FastAPI)
**Windows (PowerShell):**
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.main:app --reload --port 8000
```

**Linux / macOS:**
```bash
python3 -m venv backend/.venv
source backend/venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Verify connectivity at `http://localhost:8000/health`.

### 4. Run Frontend (Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173/`.

---

## Running Tests & Builds

**Backend Unit & Integration Tests (mocked external APIs — no real keys required):**
```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

**Frontend Production Build:**
```bash
cd frontend
npm run build
```
