# RepoLens Development Log

## Current Status
- **Active Stage:** Stages 1–11 Complete (All backend unit/integration tests and frontend production build verified)

## Completed Work
### Stage 1: Project Setup, Configuration, Docker & Health Checks
- Created [docker-compose.yml](docker-compose.yml) with persistent volumes for Redis (`redis:7-alpine`) and Qdrant (`qdrant/qdrant:latest`).
- Created [backend/.env.example](backend/.env.example) documenting API keys, Redis/Qdrant URLs, configurable runtime LLM models, and `EMBEDDING_DIM`.
- Created [backend/requirements.txt](backend/requirements.txt) with Stage 1 & Stage 2 dependencies.
- Implemented [backend/config.py](backend/config.py) (`Settings` with `EMBEDDING_DIM`, directory junk exclusions, extension whitelist, size/timeout/iteration limits).
- Implemented [backend/core/redis_client.py](backend/core/redis_client.py) and [backend/core/qdrant_client.py](backend/core/qdrant_client.py) with real async health checks.
- Implemented [backend/main.py](backend/main.py) with FastAPI app, CORS configuration, and `GET /health` checking both Redis and Qdrant.
- Added unit tests in [backend/tests/test_health.py](backend/tests/test_health.py).

### Stage 2: GitHub URL Validation, Metadata, Safe Cloning & Filtering
- Implemented [backend/core/storage.py](backend/core/storage.py) (`RepoLRUCache` bounded to 15 repos with Windows read-only safe removal, `safe_resolve_path` traversal/symlink guard).
- Implemented [backend/ingestion/phase1_ingest.py](backend/ingestion/phase1_ingest.py) (HTTPS `github.com` URL normalization & SSRF checks, Redis hourly rate limit, GitHub REST API metadata & commit SHA check, 7-day Redis repo cache, shallow clone with `GIT_TERMINAL_PROMPT=0` & 45s timeout, `.gitignore`/symlink/junk/binary/minified/`@generated`/size filters, regex secret redaction).
- Added unit tests in [backend/tests/test_phase1_ingest.py](backend/tests/test_phase1_ingest.py).

### Stage 3: Tree-sitter AST Parsing & Chunking
- Added Tree-sitter and grammar packages (`python`, `javascript`, `typescript`, `cpp`, `java`, `go`) to [backend/requirements.txt](backend/requirements.txt).
- Implemented [backend/ingestion/phase2_index.py](backend/ingestion/phase2_index.py) (`CodeChunk`, Tree-sitter AST extraction for functions/classes/methods/structs/arrow functions/declarations, >150-line sub-chunk splitting with preserved signature + docstring, large-class method decomposition, Markdown header-aware & config line-based splitting, contextual header prepending, and deterministic `content_hash`).
- Added unit tests in [backend/tests/test_phase2_ast.py](backend/tests/test_phase2_ast.py).

### Stage 4: Embedding Generation & Qdrant Indexing
- Verified Python 3.14.2 binary wheels and added `fastembed`, `onnxruntime`, `openai`, and `google-genai` to [backend/requirements.txt](backend/requirements.txt).
- Updated [backend/core/qdrant_client.py](backend/core/qdrant_client.py) with `ensure_repolens_collection` (Cosine `dense` vector sized by `EMBEDDING_DIM` + `sparse` BM25 with `Modifier.IDF` + keyword payload indexes + schema dimension check), `fetch_existing_point_ids`, `update_points_commit_sha`, and `upsert_points_batch`.
- Updated [backend/ingestion/phase2_index.py](backend/ingestion/phase2_index.py) with `DenseEmbedder` (OpenAI + Gemini with dimension validation), `SparseBM25Embedder` (`fastembed` `Qdrant/bm25`), deterministic `uuid5` `compute_point_id`, and `index_chunks_to_qdrant` (50–100 chunk batching + `content_hash` reuse).
- Added unit tests in [backend/tests/test_phase2_indexing.py](backend/tests/test_phase2_indexing.py).

### Stage 5: Hybrid Retrieval & Dependency Graph
- Updated [backend/core/qdrant_client.py](backend/core/qdrant_client.py) with `build_search_filter`, `HybridSearchHit`, and `hybrid_search` (Dense + Sparse BM25 `Prefetch` merged with `FusionQuery(fusion=models.Fusion.RRF)`, strictly scoped to `repo_key` and `commit_sha` plus optional `file_filter` and `language`).
- Updated `_extract_imports` in [backend/ingestion/phase2_index.py](backend/ingestion/phase2_index.py) to preserve Python `relative_import` paths (`from . import ...`).
- Implemented [backend/ingestion/graph_builder.py](backend/ingestion/graph_builder.py) (`DependencyGraph`, `build_dependency_graph` supporting Python, JS/TS/TSX, C/C++, Java, Go forward + reverse `imported_by` lookups, and Redis persistence under `graph:{repo_key}:{commit_sha}`).
- Added unit tests in [backend/tests/test_stage5_retrieval_graph.py](backend/tests/test_stage5_retrieval_graph.py).

### Stage 6: LangGraph Tools & Agent Orchestration
- Added `langgraph`, `langchain-core`, and `langchain-google-genai` to [backend/requirements.txt](backend/requirements.txt) (installed with Python 3.14.2 binary wheels).
- Created [backend/agent/state.py](backend/agent/state.py) (`AgentState` `TypedDict` with `messages`, `repo_key`, `commit_sha`, `iterations`, `citations`, `trace_steps`).
- Created [backend/agent/prompts.py](backend/agent/prompts.py) enforcing `[[relative/path/to/file.ext:start-end]]` citations and strict anti-prompt-injection rules treating repo files as untrusted data.
- Created [backend/agent/tools.py](backend/agent/tools.py) with all 5 repository-scoped `@tool` functions (`get_file_tree`, `hybrid_search`, `read_file_lines`, `find_references` with `rg` + Python regex fallback, `get_dependency_graph`), full exception handling, and path-traversal protection.
- Created [backend/agent/graph.py](backend/agent/graph.py) implementing the router node (`fast_overview` vs `complex` ReAct loop), 5-iteration hard cap with forced final synthesis, and `MemorySaver` checkpointer keyed by `thread_id`.
- Added mocked unit tests in [backend/tests/test_stage6_agent.py](backend/tests/test_stage6_agent.py).

### Stage 7: Citation Verification & QA Caching
- Created [backend/agent/verifier.py](backend/agent/verifier.py) (`verify_citations`, `VerifiedCitation`, `RejectedCitation`, `VerificationResult`) to validate all `[[path:start-end]]` and single-line `[[path:line]]` citations against `valid_files`, path-traversal guards, and actual file line counts, stripping invalid citations cleanly.
- Updated [backend/config.py](backend/config.py) & [backend/.env.example](backend/.env.example) with configurable `qa_cache_ttl_seconds` (`QA_CACHE_TTL_SECONDS`).
- Updated [backend/core/redis_client.py](backend/core/redis_client.py) with `normalize_qa_query`, `qa_cache_key` (`qa:{repo_key}:{commit_sha}:{sha256(normalized_query)}`), `get_cached_qa_response`, and `set_cached_qa_response`.
- Hardened relative-path prefix normalization (`./` only instead of `lstrip("./")`) in [backend/agent/tools.py](backend/agent/tools.py) and [backend/ingestion/graph_builder.py](backend/ingestion/graph_builder.py).
- Added unit tests in [backend/tests/test_stage7_verifier_cache.py](backend/tests/test_stage7_verifier_cache.py).

### Stage 8: FastAPI SSE Endpoints
- Implemented all remaining API routes and Pydantic models in [backend/main.py](backend/main.py):
  - `POST /ingest`: Genuine SSE stream (`validating`, `cache_hit`/`cache_miss`, `cloning`, `filtering`, `redacting`, `parsing`, `embedding`, `indexing`, `done`, `error`) with client disconnect handling.
  - `GET /repos`: Recent repositories list from Redis sorted set + metadata cache.
  - `GET /tree`: Nested directory/file JSON tree from indexed file list.
  - `GET /file`: Raw file content, `total_lines`, and language detection with strict path-traversal and `valid_files` protection.
  - `POST /chat`: Genuine SSE stream (`trace`, `token`, `citations`, `done`, `error`) integrating Redis QA cache, LangGraph `astream_events(version="v2")`, `MemorySaver` checkpointer, and deterministic `verify_citations`.
- Added mocked API & SSE unit tests in [backend/tests/test_stage8_api.py](backend/tests/test_stage8_api.py).

### Stage 9: React Frontend & Monaco Integration
- Scaffolded `frontend/` with Vite, React, Tailwind CSS v4, `framer-motion`, `react-resizable-panels`, `@monaco-editor/react`, `axios`, and `lucide-react`.
- Created [frontend/src/api/client.js](frontend/src/api/client.js) (`fetchHealth`, `fetchRepos`, `fetchTree`, `fetchFile`).
- Built a neutral carbon Linear/Zed/Cursor/Raycast IDE UI (`#0A0A0B` canvas, `#0F0F11` sidebars/header, `#151517` elevated controls, `rgba(255,255,255,0.07)` hairlines):
  - [frontend/src/App.jsx](frontend/src/App.jsx): 42px top bar, geometric mark, quiet repo breadcrumb, `Search ⌘K` beveled trigger, functional Online/Offline dot, `#F4F4F5` `Ingest` CTA, 20/40/40 resizable desktop layout, mobile `Files | Code | Chat` tabs with `layoutId` spring indicator, 24px bottom status bar, and `<MotionConfig reducedMotion="user">`.
  - [frontend/src/components/CommandPalette.jsx](frontend/src/components/CommandPalette.jsx): `AnimatePresence` + `layoutId` Raycast-style `⌘K` command palette.
  - [frontend/src/components/FileTree.jsx](frontend/src/components/FileTree.jsx): Minimalist explorer with faint fading placeholder rows, `layoutId` active file highlight, search filter, and error/loading states.
  - [frontend/src/components/CodeViewer.jsx](frontend/src/components/CodeViewer.jsx): Precision command-style URL bar with cursor-tracking neutral hairline sheen, blinking terminal caret, inline `Ingest →` CTA, plain-text sample repo links (`↗`), and read-only Monaco Editor (`repolens-carbon` theme).
  - [frontend/src/components/ChatPanel.jsx](frontend/src/components/ChatPanel.jsx): Bottom-anchored Cursor/Claude Code style assistant panel with hairline prompt starters (`↵` keycap on hover) and composer with neutral sheen.

### Stage 10: Streaming Chat, Citations, Diagrams & Repository Management
- Installed `react-markdown`, `remark-gfm`, and `mermaid` in `frontend/`.
- Updated [frontend/src/api/client.js](frontend/src/api/client.js) with buffered `fetch` + `ReadableStream` SSE helpers (`streamSSE`, `streamIngest`, `streamChat`) supporting `AbortController` cancellation.
- Created [frontend/src/components/IngestModal.jsx](frontend/src/components/IngestModal.jsx) with live SSE pipeline progress (`validating` → `indexing`), monochrome `Cache Hit` badge, `redacted_secrets_count`, and error card.
- Created [frontend/src/components/TraceAccordion.jsx](frontend/src/components/TraceAccordion.jsx) with smooth `framer-motion` height transitions that auto-collapse once streaming completes.
- Created [frontend/src/components/CitationPill.jsx](frontend/src/components/CitationPill.jsx) to render `[[path:start-end]]` and `[[path:line]]` citations inside Markdown (preserving code blocks) and jump Monaco + mobile Code tab directly to the cited lines.
- Created [frontend/src/components/MermaidBlock.jsx](frontend/src/components/MermaidBlock.jsx) with `mermaid.parse()` syntax validation, zoom controls, SVG download, and raw-code + Copy fallback.
- Wired live streaming chat, `Stop generating`, `Copy answer`, `Architecture` / `Onboarding` quick actions, `localStorage` repo/chat persistence, and inline `CodeViewer` / `CommandPalette` ingestion in [frontend/src/components/ChatPanel.jsx](frontend/src/components/ChatPanel.jsx) and [frontend/src/App.jsx](frontend/src/App.jsx).

### Stage 11: Integration Testing, Security Audit & Documentation
- Audited path-traversal resistance, SSRF/URL validation, Git argument safety (`git clone --depth 1 --`), secret redaction ordering, CORS defaults, and frontend env exposure (`VITE_API_URL` only).
- Hardened URL-encoded (`%2e%2e%2f`), null-byte, and Windows drive-letter rejection across [backend/core/storage.py](backend/core/storage.py), [backend/main.py](backend/main.py), and [backend/agent/verifier.py](backend/agent/verifier.py), and added `--` argument separator to `git clone` in [backend/ingestion/phase1_ingest.py](backend/ingestion/phase1_ingest.py).
- Added end-to-end mocked pipeline integration and security regression tests in [backend/tests/test_stage11_integration.py](backend/tests/test_stage11_integration.py).
- Created portfolio-ready [README.md](README.md) with Mermaid architecture diagram, stack summary, environment setup, and run/test commands.

- Updated [backend/config.py](backend/config.py), [backend/core/qdrant_client.py](backend/core/qdrant_client.py), [backend/main.py](backend/main.py), [.gitignore](.gitignore), and [backend/.env.example](backend/.env.example) to support embedded local Qdrant disk storage (`QDRANT_URL=local` or blank, storing vectors in `backend/qdrant_data/`) while preserving remote `QDRANT_URL` + `QDRANT_API_KEY` compatibility; added [backend/tests/test_qdrant_local.py](backend/tests/test_qdrant_local.py).

## Pending Work
- Live end-to-end smoke run on host once Docker Desktop (Redis + Qdrant) and runtime API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`) are configured in `backend/.env`.

## Local Setup & Commands

### 1. Infrastructure (Docker Compose)
**Windows (PowerShell) & Linux (bash):**
```bash
docker compose up -d
```
Verify containers:
```bash
docker compose ps
```

### 2. Backend Setup
**Windows (PowerShell):**
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Copy-Item backend\.env.example backend\.env
uvicorn backend.main:app --reload --port 8000
```

**Linux / macOS (bash):**
```bash
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
uvicorn backend.main:app --reload --port 8000
```

### 3. Running Backend Tests
From repository root (`RepoLens/`):
```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

## Known Environment Notes & Issues
1. **Docker not installed on current host:** `docker` and `docker compose` were not found during initial environment inspection. Docker Desktop (Windows) or Docker Engine + Compose plugin must be installed manually to run Redis and Qdrant locally via `docker-compose.yml`.
2. **Python 3.14.2 installed:** Host runs Python 3.14.2; later stages (`tree-sitter`, `fastembed`/`onnxruntime`, `langgraph`) will be verified for prebuilt wheel compatibility when added.
3. **`ripgrep` (`rg`) not installed:** `find_references` in Stage 6 should support a pure-Python regex fallback when `rg` is absent.
4. **Spec filename:** The specification file in the workspace root is named `SPEC.md.txt`.
