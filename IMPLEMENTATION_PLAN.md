# RepoLens — Implementation Plan

## 1. Project Overview
**RepoLens** is an agentic codebase intelligence platform that accepts a public GitHub repository URL, validates and ingests it safely, indexes source code using AST-aware chunking and hybrid vectors (Dense + Sparse BM25) in **Qdrant**, caches repositories and QA responses in **Redis**, and answers developer questions using a **LangGraph** multi-step tool-calling agent with **verified clickable line citations** and live SSE streaming.

---

## 2. Technology Stack
- **Backend API:** Python 3.11+ (verified on 3.14.2), FastAPI, Uvicorn, SSE (`StreamingResponse`)
- **Agent Orchestration:** LangGraph (cyclic state machine + checkpointer + `astream_events` v2)
- **LLM (Runtime, env-configurable):**
  - Routing / Tool-calling: `gemini-2.5-flash`
  - Complex Architecture / Synthesis: `gemini-2.5-pro`
- **Embeddings & Retrieval:**
  - Dense: OpenAI `text-embedding-3-large` (`EMBEDDING_DIM` in `config.py`) or Gemini `text-embedding-004`
  - Sparse (BM25): `fastembed` (`Qdrant/bm25`)
  - Vector DB: Qdrant (Dense + Sparse Hybrid + Reciprocal Rank Fusion)
- **Caching & Rate Limiting:** Redis (7-day repo cache, QA cache, IP rate limiting, dependency graph)
- **AST Parsing:** Tree-sitter (Python, JS/JSX, TS/TSX, C++, Java, Go)
- **Frontend:** React (Vite), Tailwind CSS, `react-resizable-panels`, `@monaco-editor/react`, `react-markdown`, `remark-gfm`, `mermaid`, `lucide-react`, Axios + `fetch` `ReadableStream`
- **Infrastructure:** Docker Compose (Redis + Qdrant with persistent volumes)

---

## 3. Project Folder Structure
```text
RepoLens/
├── docker-compose.yml              # Redis + Qdrant with persistent volumes
├── SPEC.md                         # Master specification
├── DEVELOPMENT.md                  # Build log, commands, known issues
├── IMPLEMENTATION_PLAN.md          # This plan
├── pyproject.toml                  # Pytest configuration
└── backend/
    ├── requirements.txt
    ├── .env.example
    ├── main.py                     # FastAPI app + CORS + routes + SSE
    ├── config.py                   # Typed settings, whitelists, limits
    ├── core/
    │   ├── redis_client.py         # Repo cache, QA cache, rate limiting, health
    │   ├── qdrant_client.py        # Collection setup, hybrid upsert & RRF query, health
    │   └── storage.py              # Bounded LRU disk cache (max 15 repos)
    ├── ingestion/
    │   ├── phase1_ingest.py        # URL normalize/validate, GitHub API, shallow clone, filter, redact
    │   ├── phase2_index.py         # Tree-sitter AST chunker, contextual headers, batch embed, upsert
    │   └── graph_builder.py        # Lightweight import/dependency adjacency list
    ├── agent/
    │   ├── state.py                # AgentState TypedDict
    │   ├── tools.py                # 5 @tool functions
    │   ├── prompts.py              # System prompt (citation contract + anti-prompt-injection)
    │   ├── graph.py                # LangGraph nodes, conditional edges, checkpointer
    │   └── verifier.py             # Deterministic post-generation citation validator
    └── tests/                      # Pytest unit & integration tests
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        ├── api/client.js           # Axios REST + fetch ReadableStream SSE helpers
        └── components/
            ├── IngestModal.jsx     # Live SSE progress + Cache Hit badge + redacted count
            ├── FileTree.jsx        # Left Pane (20%)
            ├── CodeViewer.jsx      # Center Pane (40%, Monaco read-only + line highlights)
            ├── ChatPanel.jsx       # Right Pane (40%, streaming trace + citations)
            ├── TraceAccordion.jsx  # Collapsible agent thinking trace
            ├── CitationPill.jsx    # Clickable [[path:start-end]] badge
            └── MermaidBlock.jsx    # Interactive diagram with try/catch raw-code fallback
```

---

## 4. Phased Build Order & Checklist

### Stage 1: Project Setup, Configuration, Docker & Health Checks *(Completed)*
- `docker-compose.yml` for Redis & Qdrant with persistent volumes.
- `backend/.env.example`, `backend/requirements.txt`, `backend/config.py`.
- `backend/core/redis_client.py` & `backend/core/qdrant_client.py` health checks.
- `backend/main.py` with `GET /health` (200 when healthy, 503 when degraded).
- Unit tests in `backend/tests/test_health.py` (7/7 passing).

### Stage 2: GitHub URL Validation, Metadata, Safe Cloning & Filtering
- Normalize/validate `https://github.com/<owner>/<repo>` (strip `.git`, trailing `/`, `/tree/<branch>/...`).
- Redis IP rate limiting (`ratelimit:{ip}:ingest`, 10/hr).
- GitHub REST API check (404/403 private/missing, empty repo, >100 MB rejection, `latest_commit_sha`, optional `GITHUB_TOKEN`).
- Redis repo cache check (`repo:{owner}/{repo}:sha:{sha}`, 7-day TTL).
- Shallow clone (`git clone --depth 1`, `timeout=45s`, `GIT_TERMINAL_PROMPT=0`) into bounded LRU cache (max 15 repos).
- Symlink skip, `.gitignore` (`pathspec`) + junk dirs, extension whitelist, size (>100 KB)/minified/binary/`@generated` filters, secret redaction (`[REDACTED_SECRET]`), post-filter empty check.
- Unit tests for URL normalization, SSRF/path traversal, filtering, redaction, and mocked GitHub API.

### Stage 3: Tree-sitter AST Parsing & Chunking
- Tree-sitter parsers for Python, JS/JSX, TS/TSX, C++, Java, Go.
- Extract top-level functions, classes, methods, structs, arrow functions.
- Split nodes > 150 lines while preserving signature + docstring.
- Header/line splitter for config/docs (`file_type: "config"`).
- Prepend contextual headers (`File`, `Scope`, `Imports`, `Lines`) and attach full metadata.
- Unit tests for AST chunking and exact line-number accuracy.

### Stage 4: Embedding Generation & Qdrant Indexing
- Create `repolens_chunks` collection (`dense` Cosine sized by `EMBEDDING_DIM` in `config.py` + `sparse` BM25).
- Batch dense embeddings (50–100/batch) + FastEmbed `Qdrant/bm25` sparse vectors.
- Deterministic `uuid5` point IDs from `sha256(repo_key:file_path:start_line:content_hash)` and `content_hash` reuse.
- Unit tests for embedding dimensions, batching, and deterministic IDs.

### Stage 5: Hybrid Retrieval & Dependency Graph
- Qdrant hybrid search (Dense + Sparse BM25) merged with Reciprocal Rank Fusion (RRF), filtered by `repo_key` and `commit_sha`.
- `graph_builder.py`: Extract import relationships (`file_A -> [file_B, file_C]`) and store in Redis (`graph:{repo_key}:{commit_sha}`).
- Unit tests for RRF retrieval and dependency graph extraction.

### Stage 6: LangGraph Tools & Agent Orchestration
- `AgentState` (`messages`, `repo_key`, `commit_sha`, `iterations`, `citations`, `trace_steps`).
- 5 `@tool` functions: `get_file_tree`, `hybrid_search`, `read_file_lines`, `find_references` (with Python regex fallback if `rg` is absent), `get_dependency_graph`.
- Router node (fast path for simple overview vs. ReAct loop capped at 5 iterations).
- Checkpointer (`MemorySaver` / Redis) keyed by `thread_id`.
- Anti-prompt-injection system prompt treating repo content as untrusted data.

### Stage 7: Citation Verification & QA Caching
- Deterministic `verifier.py`: extract `[[relative/path/to/file.ext:start-end]]`, verify file exists in indexed repo and `end_line <= total_lines`, reject invalid citations.
- Redis QA cache (`qa:{repo_key}:{commit_sha}:{sha256(normalized_query)}`).
- Unit tests for citation verification and path-traversal prevention.

### Stage 8: FastAPI SSE Endpoints
- `POST /ingest` (SSE: `validating`, `cache_hit`/`cache_miss`, `cloning`, `filtering`, `redacting`, `parsing`, `embedding`, `indexing`, `done`, `error`).
- `GET /repos`, `GET /tree`, `GET /file` (path-traversal protected).
- `POST /chat` (SSE via `astream_events` v2: `trace`, `token`, `citations`, `done`, `error`).

### Stage 9: React Frontend & Monaco Integration
- Vite + React + Tailwind dark 3-pane resizable workspace (`20%` FileTree | `40%` Monaco CodeViewer | `40%` ChatPanel) + mobile tabs (`Files | Code | Chat`).
- Searchable collapsible FileTree + indexed files badge.
- Read-only Monaco Editor with line highlighting and auto-scroll.

### Stage 10: Streaming Chat, Citations, Diagrams & Repo Management
- `fetch` `ReadableStream` SSE client for `/ingest` and `/chat`.
- `IngestModal` with live progress checklist, `Cache Hit` badge, `redacted_secrets_count`.
- `TraceAccordion` (collapsible thinking trace), `CitationPill` (click → fetch `/file` → open & highlight in Monaco), `MermaidBlock` (zoom/SVG download + `try/catch` raw fallback).
- Quick action buttons (`Generate Architecture Diagram`, `Generate Onboarding Guide`) + `localStorage` repo switcher & chat history.

### Stage 11: Integration Testing, Security Checks & Documentation
- End-to-end verification: Docker → Backend → Frontend → Ingest → Query → Citation Click → Cache Hit on re-ingest.
- Security audit (SSRF, path traversal, symlink escape, secret redaction, prompt injection).
- Final `README.md` and `DEVELOPMENT.md` updates.

---

## 5. Key Technical Risks & Mitigations
1. **Docker not installed on host:** Docker Desktop must be installed manually to run Redis and Qdrant locally.
2. **Python 3.14.2 wheel compatibility:** Verify `tree-sitter`, `fastembed`/`onnxruntime`, and `langgraph` wheels before Stage 3/4.
3. **`ripgrep` (`rg`) absent on Windows:** `find_references` will use `rg` if available, with a pure-Python regex fallback.
4. **Windows file locks on `.git`:** LRU cache eviction will use an `onexc`/`onerror` permission handler for read-only `.git` files.
