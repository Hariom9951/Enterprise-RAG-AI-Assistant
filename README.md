<div align="center">

# NexusAI — Enterprise RAG AI Assistant

**An AI-powered knowledge assistant for uploading enterprise documents, running hybrid semantic-keyword retrieval with `pgvector`, and conversing through grounded streaming RAG and tool-calling agents.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://enterprise-rag-ai-assistant-tau.vercel.app)
[![API Docs](https://img.shields.io/badge/API%20Docs-Swagger%20UI-85EA2D?style=for-the-badge&logo=swagger&logoColor=black)](https://nexusai-backend-cq5i.onrender.com/docs)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.6-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-16.2.10-000000?logo=next.js&logoColor=white)](https://nextjs.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)](https://github.com/pgvector/pgvector)
[![Redis](https://img.shields.io/badge/Redis-5.2-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![Celery](https://img.shields.io/badge/Celery-5.4.0-37814A?logo=celery&logoColor=white)](https://docs.celeryq.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

[Live Deployment](#live-deployment) • [Overview](#overview) • [Features](#features) • [Architecture](#system-architecture) • [RAG Pipeline](#rag-pipeline) • [API Docs](#api-documentation) • [Local Setup](#local-installation-and-setup) • [Deployment](#deployment)

</div>

---

## Live Deployment

NexusAI is live on **Vercel** (frontend) and **Render** (backend via GHCR):

| Resource | URL / Reference | Notes |
|---|---|---|
| **Live Application (Frontend)** | [enterprise-rag-ai-assistant-tau.vercel.app](https://enterprise-rag-ai-assistant-tau.vercel.app) | Hosted on Vercel |
| **Backend API Base** | [nexusai-backend-cq5i.onrender.com/api/v1/](https://nexusai-backend-cq5i.onrender.com/api/v1/) | FastAPI v1 REST & SSE endpoints |
| **Swagger API Documentation** | [nexusai-backend-cq5i.onrender.com/docs](https://nexusai-backend-cq5i.onrender.com/docs) | Interactive OpenAPI UI |
| **Backend Health Check** | [nexusai-backend-cq5i.onrender.com/api/v1/health](https://nexusai-backend-cq5i.onrender.com/api/v1/health) | API, database, and Redis status |
| **GHCR Docker Image** | [`ghcr.io/hariom9951/enterprise-rag-ai-assistant:latest`](https://github.com/Hariom9951/Enterprise-RAG-AI-Assistant/pkgs/container/enterprise-rag-ai-assistant) | Public `linux/amd64` cloud container |

- **Active Cloud Profile:** The live Render + Vercel deployment runs **Profile B (`DEPLOYMENT_PROFILE=cloud`)** using Gemini API embeddings (`gemini-embedding-001`), FastAPI `BackgroundTasks`, and lightweight container dependencies (`Dockerfile.render` + `backend/requirements-render.txt`). The full **Enterprise Edition (`DEPLOYMENT_PROFILE=enterprise`)** with PyTorch, SentenceTransformers (`BAAI/bge-base-en-v1.5`), Celery workers/Beat, LangGraph, and the 6-service Docker Compose stack remains completely preserved for local development and dedicated server deployments.
- **Cold-Start Notice:** Because the backend runs on **Render Free**, the instance spins down after inactivity and may take ~30–60 seconds to wake on the first request.
- **Verification Scope:** Automated GitHub Actions checks, offline mocked test suites, and 512 MB / 0.1 CPU container smoke tests verify core builds and workflows, while not every live production feature, third-party quota path, or security property has been independently verified against the deployed endpoints.

---

## Overview

**NexusAI (Enterprise RAG AI Assistant)** is a full-stack Retrieval-Augmented Generation (RAG) and agentic AI workspace built with **FastAPI**, **Next.js**, **PostgreSQL + `pgvector`**, and **Redis**. Users can ingest PDF, DOCX, and TXT files, search across their private knowledge base using dense vector similarity fused with keyword matching, chat with real-time Server-Sent Events (SSE) citations, persist long-term user memories, and connect personal **GitHub** and **Google Drive** accounts via OAuth 2.0.

### Why NexusAI?

- **Problem:** Enterprise knowledge is scattered across uploaded documents, repositories, and cloud drives, while raw LLM prompts lack private context, traceability, and tenant isolation.
- **How it works:** Uploaded files are validated, extracted, semantically chunked, and embedded into 768-dimensional vectors stored in `pgvector` with an HNSW cosine index. At query time, dense vector search and keyword search are merged using **Reciprocal Rank Fusion (RRF)** and optional multi-factor reranking before grounded generation via **Google Gemini** or **Groq**.
- **Target use cases:** Internal engineering documentation Q&A, policy/compliance lookup with inline citations, personal knowledge workspaces, and multi-source agentic research across uploaded files plus GitHub/Google Drive.

---

## Features

All features listed below are implemented in the repository and verified against backend/frontend source modules:

- **Authentication & Session Security:** Email/password registration and login (`bcrypt`), HS256 JWT access tokens, single-use SHA-256 refresh token rotation with family theft revocation backed by Redis + PostgreSQL fallback.
- **Document Management & Deduplication:** Streaming upload of `.pdf`, `.docx`, and `.txt` files (up to `50 MB`), MIME + magic-byte validation, per-user SHA-256 duplicate detection, rename, delete, chunk inspection, and status tracking.
- **Automated Ingestion & Embeddings:** Text extraction (`PyMuPDF`, `python-docx`, `charset-normalizer`), semantic token-aware chunking (`tiktoken`), and 768-dimensional embeddings supporting either local `SentenceTransformer` (`BAAI/bge-base-en-v1.5`) or Gemini REST embeddings (`gemini-embedding-001`) via Celery or FastAPI `BackgroundTasks`.
- **Hybrid Search & Reranking:** Dense `pgvector` cosine distance (`<=>`) combined with SQL keyword filtering via Reciprocal Rank Fusion (`RRF_K = 60.0`) and an optional freshness/metadata reranker.
- **Grounded RAG & Streaming Chat:** Context-budgeted answer generation with inline `[1]`, `[2]` citations, abstention handling when no relevant context is found, persistent conversation threads, bounded turn history, and real-time SSE streaming (`/chat`).
- **Multi-Provider LLM Switching:** Switchable runtime support for **Google Gemini** and **Groq Cloud** across RAG, streaming chat, and the Agent Workspace.
- **Agent Workspace:** Bounded ReAct-style tool orchestration (up to `5` tool calls and `60s` wall-clock budget) with prompt-injection checks, execution timelines, evidence inspection, and tenant-isolated tools (`semantic_search`, `document_lookup`, `citation`, `conversation_history`, `github_search`, `google_drive_search`).
- **Connected Personal Apps (OAuth 2.0):** Per-user **GitHub** and **Google Drive** OAuth flows with CSRF state, PKCE (`S256`), AES-256-GCM encrypted token vault storage, and connect/disconnect lifecycle management. *(Note: Gmail and LinkedIn endpoints/tools remain unactivated scaffolding returning HTTP `501`.)*
- **User Memory CRUD & Grounding:** Persistent structured user memories (`/memories`) with semantic/keyword lookup, duplicate protection, and contextual injection.
- **Workspace Analytics Dashboard:** Per-user document, chunk, search latency, RAG, and agent usage statistics (`/dashboard/statistics`).
- **Dual Binary Storage:** Supports local filesystem storage (`storage/`) for development and SigV4-signed **Cloudflare R2** object storage (`r2://`) for stateless cloud deployments.

---

## Screenshots / Demo

> **Note:** Visual UI screenshots and screen recordings are not yet committed to the repository (`frontend/public/` currently contains only default SVG icons).  
> When adding screenshots later, place them under `docs/assets/` and reference them with relative paths such as `![NexusAI Chat Workspace](./docs/assets/chat-workspace.png)`.

Planned showcase captures:
- Login & Workspace Dashboard (`/dashboard`)
- Document Upload & Processing Status (`/upload`, `/documents`)
- Streaming RAG Chat with Citations (`/chat`)
- Agent Workspace Execution Timeline (`/agent`)
- Settings & OAuth App Connections (`/settings`, `/settings/memory`)

---

## System Architecture

```mermaid
flowchart LR
    User["User Browser"] --> FE["Next.js 16 Frontend<br/>App Router / Tailwind CSS"]
    FE -->|"HTTPS + JWT + CORS + SSE"| API["FastAPI Backend<br/>Uvicorn ASGI"]

    subgraph AuthSecurity["Middleware & Security"]
        API --> Sec["Rate Limit / Security Headers /<br/>Body Limit / Auth Dependencies"]
    end

    API -->|"Upload & Extract"| Storage["Storage Service<br/>Local Disk or Cloudflare R2"]
    API -->|"Async Dispatch"| Tasks["Celery Worker or<br/>FastAPI BackgroundTasks"]
    Tasks -->|"Extract + Chunk"| Proc["PyMuPDF / python-docx /<br/>tiktoken"]
    Proc -->|"768-dim Vectors"| Emb["Embedding Service<br/>PyTorch / ONNX / Gemini"]

    Tasks -->|"Read / Write"| PG[("PostgreSQL + pgvector<br/>HNSW Cosine Index")]
    API -->|"Hybrid Search / CRUD / Auth"| PG

    API -->|"OAuth State / Rate Limit /<br/>Revocation / Cache / Broker"| Redis[("Redis<br/>Local TCP or Upstash rediss://")]

    API -->|"Chat / RAG / Agent"| LLM["Gemini API & Groq API"]
    API -->|"OAuth & Tool Search"| Apps["GitHub & Google Drive APIs"]
```

## Dual Deployment Architecture

NexusAI supports **two runtime profiles from a single shared codebase** via `DEPLOYMENT_PROFILE`:

```mermaid
flowchart TB
    Repo["Single Repository (app/ + frontend/)"] --> ProfileA["Profile A: Enterprise Edition<br/>DEPLOYMENT_PROFILE=enterprise"]
    Repo --> ProfileB["Profile B: Lightweight Cloud Edition<br/>DEPLOYMENT_PROFILE=cloud"]

    ProfileA --> EntStack["requirements.txt + Docker Compose<br/>PyTorch + SentenceTransformers (BGE)<br/>Celery Worker + Beat + Local Redis/PG"]
    ProfileB --> CloudStack["Dockerfile.render + requirements-render.txt<br/>GHCR -> Render Free (512 MB RAM)<br/>Gemini API Embeddings + BackgroundTasks<br/>Vercel + Neon + Upstash + R2 (Optional)"]
```

| Dimension | Profile A — Full Enterprise Edition | Profile B — Lightweight Cloud Edition |
|---|---|---|
| `DEPLOYMENT_PROFILE` | `enterprise` (default) | `cloud` |
| **Embedding Provider** | `pytorch` (`BAAI/bge-base-en-v1.5`) or `onnx` | `gemini` (`gemini-embedding-001`, 768 dims) |
| **Dependency File** | `backend/requirements.txt` (or `requirements-onnx.txt`) | `backend/requirements-render.txt` (no PyTorch/CUDA/dev tools) |
| **Background Execution** | `USE_CELERY_WORKER=true` (Celery + Redis) | `USE_CELERY_WORKER=false` (FastAPI `BackgroundTasks`, concurrency capped at `1`) |
| **Upload & Context Defaults** | `MAX_UPLOAD_SIZE_MB=50`, `EMBEDDING_BATCH_SIZE=32`, `RAG_MAX_CONTEXT_TOKENS=4000` | `MAX_UPLOAD_SIZE_MB=10`, `EMBEDDING_BATCH_SIZE=8`, `RAG_MAX_CONTEXT_TOKENS=3000` |
| **DB Pool Defaults** | `pool_size=10`, `max_overflow=20` | `pool_size=3`, `max_overflow=2` |
| **Target Hosting** | Local dev, GPU/CPU servers, Docker Compose | Vercel (Frontend) + GHCR + Render Free (Backend) + Neon + Upstash + R2 |

### Primary Data Flow

1. **Client Interaction:** Users authenticate and interact with the Next.js frontend, which calls FastAPI endpoints directly via `NEXT_PUBLIC_API_URL`.
2. **Document Upload:** `POST /api/v1/documents/upload` streams the file in `1 MB` chunks (`<= 50 MB`), verifies MIME type + magic bytes, checks per-user SHA-256 uniqueness, and stores the binary on local disk (`storage/uploads/`) or Cloudflare R2 (`r2://uploads/`).
3. **Background Processing:** When `USE_CELERY_WORKER=true`, Celery picks up the job via Redis; when `false`, FastAPI `BackgroundTasks` runs ingestion in-process.
4. **Extraction & Chunking:** `PyMuPDF`, `python-docx`, or `charset-normalizer` extracts and normalizes text into `processed_documents`, then `ChunkingService` splits content (`500` tokens target, `50` overlap).
5. **Embedding & Vector Storage:** `EmbeddingService` computes 768-dimensional vectors using either local `BAAI/bge-base-en-v1.5` or Gemini `gemini-embedding-001` and persists them into `chunks.embedding` (`pgvector`).
6. **Hybrid Retrieval:** Search/RAG queries compute a query embedding and run `pgvector` cosine distance + SQL keyword matching fused via RRF (`RRF_K = 60.0`), with optional freshness/metadata reranking.
7. **Grounded Generation & Streaming:** `RAGService` / `ChatService` / `AgentService` builds a token-budgeted context prompt (`4000` tokens max) and streams responses from Gemini or Groq back to the browser over SSE.

---

## Tech Stack

| Layer | Technologies & Libraries |
|---|---|
| **Frontend** | Next.js `16.2.10` (App Router), React `19.2.4`, TypeScript `5`, Tailwind CSS `4`, `lucide-react`, `@base-ui/react`, `shadcn` |
| **Backend** | Python `3.12`, FastAPI `0.115.6`, Uvicorn `0.32.1`, Pydantic Settings `2.7.0`, Loguru `0.7.3`, HTTPX `0.28.1` |
| **Database & Vector Store** | PostgreSQL + `pgvector` `0.3.2` (HNSW cosine index), SQLAlchemy `2.0.36` (async), `asyncpg` `0.30.0`, Alembic `1.14.0` |
| **Embeddings** | Local `sentence-transformers` `3.0.1` (`BAAI/bge-base-en-v1.5`) or Gemini REST (`gemini-embedding-001`, 768 dims MRL) |
| **AI / LLM & Agent** | Google Gemini API, Groq Cloud API (`llama-3.3-70b-versatile` et al.), LangGraph `1.2.15`, `langchain-core` `1.6.10` |
| **Document Parsing** | `PyMuPDF` `1.25.5`, `python-docx` `1.1.2`, `charset-normalizer` `3.4.1`, `langdetect` `1.0.9`, `tiktoken` `0.8.0` |
| **Caching & Queues** | Redis `5.2.1`, Celery `5.4.0` (optional in single-service mode via FastAPI `BackgroundTasks`) |
| **Security & Auth** | `python-jose[cryptography]` `3.3.0`, `passlib[bcrypt]` `1.7.4`, `bcrypt` `4.2.1`, AES-256-GCM vault |
| **Storage & DevOps** | Local filesystem or Cloudflare R2 (SigV4 over `httpx`), Docker & Docker Compose, Supervisord, GitHub Actions CI |

---

## RAG Pipeline

### 1. Document Ingestion
- **Supported formats:** `.pdf` (`application/pdf`), `.docx` (`application/vnd.openxmlformats-officedocument.wordprocessingml.document`), `.txt` (`text/plain`).
- **Validation:** Extension allowlist, strict extension-to-MIME matching, magic-byte inspection (`%PDF`, `PK\x03\x04`), streaming `1 MB` chunked read capped at `MAX_UPLOAD_SIZE_MB=50`, and per-user SHA-256 duplicate rejection (`409 Conflict`).

### 2. Processing & Chunking
- **Extraction:** `ProcessorFactory` dispatches PDF/DOCX/TXT extraction (`PyMuPDF`, `python-docx`, `charset-normalizer`) and detects ISO 639-1 language (`langdetect`), persisting results in `processed_documents`.
- **Chunking:** Semantic token-bounded splitting using `tiktoken` (`TOKENIZER_NAME=cl100k_base`) with `DEFAULT_CHUNK_SIZE=500`, `DEFAULT_CHUNK_OVERLAP=50`, and `MAX_CHUNK_SIZE=1000`.

### 3. Multi-Provider Embeddings & Space Isolation
- **Three providers (`EMBEDDING_PROVIDER`):**
  - `pytorch` *(alias `local`, enterprise default)*: Lazy-loads `BAAI/bge-base-en-v1.5` (`SentenceTransformer`, `EMBEDDING_BATCH_SIZE=32`).
  - `onnx` *(optional lightweight local)*: Lazy-loads quantized ONNX `BAAI/bge-base-en-v1.5` via `fastembed` (`CPUExecutionProvider`, `EMBEDDING_ONNX_THREADS=1`, serialized inference).
  - `gemini` *(cloud default)*: Async HTTP calls to `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents` with `outputDimensionality=768`, bounded retries, and L2-normalization (no PyTorch dependency).
- **Space Isolation & Safe Re-Indexing:** Retrieval filters by `Chunk.embedding_model == active_model` so vectors from incompatible embedding models are never mixed. Use `GET /api/v1/documents/embedding-compatibility` and `POST /api/v1/documents/reindex` when switching providers.
- **Persistence:** 768-dimensional vectors (`VECTOR_DIMENSION=768`) are written to `chunks.embedding` (`pgvector.sqlalchemy.Vector(768)`) indexed with HNSW cosine similarity (`ix_chunks_embedding`). *(Note: SQLite tests fall back to in-Python cosine similarity.)*

### 4. Retrieval & Reranking
- **Semantic search:** PostgreSQL `Chunk.embedding.cosine_distance(v_query)` mapped to `[0.0, 1.0]` when `normalize_scores=True`.
- **Keyword search:** SQL case-insensitive matching scoped to `Document.user_id`.
- **Hybrid search:** Merges dense semantic and keyword candidate lists using **Reciprocal Rank Fusion** with `RRF_K = 60.0`.
- **Optional Reranker (`Reranker`):** Combines `0.70 * similarity_score + 0.20 * freshness_decay + 0.10 * metadata_weight` (exponential time decay with a 720-hour / 30-day half-life, plus `verified` / `high` / `critical` chunk metadata boost).
- **Filters & Limits:** Supports filtering by `document_ids`, `languages`, `start_date`, `end_date`, and JSON `metadata`; `RAG_TOP_K=5` default in RAG (`top_k=10` in search).

### 5. Generation & Streaming
- **Context assembly:** Allocates chunks up to `RAG_MAX_CONTEXT_TOKENS=4000` (`RAG_TEMPERATURE=0.2`, `RAG_MAX_OUTPUT_TOKENS=1000`).
- **Grounded prompting:** Instructs the LLM to reason strictly from retrieved passages, cite chunk indices (`[1]`, `[2]`), and return an explicit abstention message (`NO_CONTEXT_ABSTENTION_MESSAGE`) if no context qualifies.
- **Streaming:** Chat endpoints stream incremental tokens and metadata over SSE (`Content-Type: text/event-stream`, `X-Accel-Buffering: no`).

---

## AI Models and Providers

| Purpose | Provider | Verified Models / Configuration |
|---|---|---|
| **Primary / Default LLM** | Google Gemini | `LLM_PROVIDER=gemini`, `GEMINI_MODEL=gemini-3.5-flash` (supports `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-2.5-flash`, `gemini-2.5-pro`) |
| **Secondary LLM** | Groq Cloud | `LLM_PROVIDER=groq`, `GROQ_MODEL=llama-3.3-70b-versatile` (also supports `llama-3.1-8b-instant`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| **PyTorch Embeddings** | Hugging Face / PyTorch | `EMBEDDING_PROVIDER=pytorch` (or `local`), `EMBEDDING_MODEL=BAAI/bge-base-en-v1.5` (`768` dims) |
| **ONNX Embeddings** | FastEmbed / ONNX Runtime | `EMBEDDING_PROVIDER=onnx`, `EMBEDDING_MODEL=BAAI/bge-base-en-v1.5` (quantized CPU ONNX) |
| **Cloud Embeddings** | Google Gemini REST API | `EMBEDDING_PROVIDER=gemini`, `gemini-embedding-001` with `outputDimensionality=768` |

- Provider selection and fallback validation are handled cleanly in `resolve_provider_and_model()` and `get_llm_provider()` without silently mixing incompatible provider keys. Configure keys solely via environment variables (`GEMINI_API_KEY`, `GROQ_API_KEY`).

---

## Integrations

### Implemented & Active

1. **GitHub OAuth & Tool Search (`github`)**
   - Initiates OAuth via `GET /api/v1/oauth/github/authorize` (`GITHUB_OAUTH_SCOPES=repo` by default).
   - Stores encrypted user tokens in PostgreSQL (`user_connected_apps`) via AES-256-GCM (`ENCRYPTION_MASTER_KEY`).
   - Powers `github_search` in the Agent Workspace so authenticated users can search their connected repositories and issues.
2. **Google Drive OAuth & Tool Search (`google_drive`)**
   - Uses OAuth 2.0 + PKCE (`S256`) with read-only scope (`https://www.googleapis.com/auth/drive.readonly`) and supports token refresh.
   - Powers `google_drive_search` in the Agent Workspace for searching connected Drive files and retrieving file content.

### Scaffolding Only (Not Active)

- `gmail` and `linkedin` OAuth routes return HTTP `501 Not Implemented`; `jira_tool.py` and `notion_tool.py` exist in source but are deactivated from the default `ToolRegistry`.

---

## Database Design

NexusAI uses PostgreSQL with the `pgvector` extension, managed via 13 Alembic migrations (current head: `e7f8a9b0c1d2`).

```mermaid
erDiagram
    users ||--o{ refresh_tokens : owns
    users ||--o{ user_connected_apps : links
    users ||--o{ user_memories : stores
    users ||--o{ documents : uploads
    users ||--o{ search_queries : logs
    users ||--o{ rag_queries : logs
    users ||--o{ chat_sessions : opens
    users ||--o{ agent_runs : executes

    documents ||--o| processed_documents : extracts
    documents ||--o{ chunks : splits
    chat_sessions ||--o{ chat_messages : contains
    agent_runs ||--o{ agent_tool_calls : records
```

- **Vector Indexing:** `chunks.embedding` stores `Vector(768)` embeddings with an HNSW cosine operator index (`ix_chunks_embedding`) created in migration `51f133e6de2a`.
- **Tenant Isolation:** Every user-owned table (`documents`, `chat_sessions`, `user_memories`, `user_connected_apps`, `agent_runs`, `refresh_tokens`, `search_queries`, `rag_queries`) is scoped by `user_id`.

---

## API Documentation

All API v1 routes are mounted under `API_V1_PREFIX=/api/v1`. Interactive OpenAPI documentation is available live at [nexusai-backend-cq5i.onrender.com/docs](https://nexusai-backend-cq5i.onrender.com/docs), or locally at `http://localhost:8000/docs`, `http://localhost:8000/redoc`, and `http://localhost:8000/openapi.json` (see also [API_DOCUMENTATION.md](./API_DOCUMENTATION.md)).

<details>
<summary><strong>Verified API v1 Endpoint Reference</strong></summary>

| Category | Method | Endpoint | Purpose | Auth Required |
|---|---|---|---|---|
| **Root & Health** | `GET` | `/api/v1/` | API root metadata | No |
| **Root & Health** | `GET` | `/api/v1/health` | Component health check (DB & Redis) | No |
| **Root & Health** | `GET` | `/api/v1/ready` | Readiness probe (HTTP `503` if unready) | No |
| **Root & Health** | `GET` | `/api/v1/live` | Liveness probe | No |
| **Root & Health** | `GET` | `/api/v1/metrics` | System/latency metrics | No |
| **Authentication** | `POST` | `/api/v1/auth/register` | Create user account | No |
| **Authentication** | `POST` | `/api/v1/auth/login` | Issue JWT access & refresh tokens | No |
| **Authentication** | `POST` | `/api/v1/auth/refresh` | Rotate refresh token pair | Refresh token |
| **Authentication** | `POST` | `/api/v1/auth/logout` | Revoke active refresh family | Bearer JWT |
| **Users** | `GET` | `/api/v1/users/me` | Get authenticated user profile | Bearer JWT |
| **Documents** | `POST` | `/api/v1/documents/upload` | Upload PDF/DOCX/TXT document | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents` | List current user's documents | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}` | Get document metadata | Bearer JWT |
| **Documents** | `PATCH` | `/api/v1/documents/{document_id}` | Rename document (keeps extension) | Bearer JWT |
| **Documents** | `DELETE` | `/api/v1/documents/{document_id}` | Delete document metadata & stored binary | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}/status` | Poll document processing state | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}/text` | Retrieve extracted text | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}/chunks` | List document semantic chunks | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}/chunk-summary` | Get chunk token statistics | Bearer JWT |
| **Documents** | `POST` | `/api/v1/documents/{document_id}/embed` | Trigger/rerun embedding generation | Bearer JWT |
| **Documents** | `POST` | `/api/v1/documents/{document_id}/reprocess` | Idempotently reprocess failed/interrupted doc | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/embedding-compatibility` | Check active embedding space compatibility | Bearer JWT |
| **Documents** | `POST` | `/api/v1/documents/reindex` | Re-index incompatible/selected user docs | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}/embedding-status` | Poll embedding progress & counts | Bearer JWT |
| **Documents** | `GET` | `/api/v1/documents/{document_id}/embedding-summary` | Get embedding model & timing summary | Bearer JWT |
| **Documents** | `POST` | `/api/v1/documents/{document_id}/search` | Hybrid search scoped to one document | Bearer JWT |
| **Jobs & Chunks** | `GET` | `/api/v1/jobs/{job_id}` | Poll Celery job state (tenant-verified) | Bearer JWT |
| **Jobs & Chunks** | `GET` | `/api/v1/chunks/{chunk_id}` | Inspect single chunk | Bearer JWT |
| **Jobs & Chunks** | `DELETE` | `/api/v1/chunks/{chunk_id}` | Delete single chunk | Bearer JWT |
| **Jobs & Chunks** | `GET` | `/api/v1/chunks/{chunk_id}/embedding` | Check chunk vector metadata | Bearer JWT |
| **Search & RAG** | `POST` | `/api/v1/search` | Hybrid or semantic vector search | Bearer JWT |
| **Search & RAG** | `POST` | `/api/v1/search/batch` | Batch search queries | Bearer JWT |
| **Search & RAG** | `GET` | `/api/v1/search/history` | List user search history | Bearer JWT |
| **Search & RAG** | `GET` | `/api/v1/search/statistics` | Get user search metrics | Bearer JWT |
| **Search & RAG** | `POST` | `/api/v1/rag/query` | Run grounded RAG Q&A across workspace | Bearer JWT |
| **Search & RAG** | `POST` | `/api/v1/rag/query/document/{document_id}` | Run RAG Q&A on a single document | Bearer JWT |
| **Search & RAG** | `GET` | `/api/v1/rag/models` | List available LLM models | Bearer JWT |
| **Search & RAG** | `GET` | `/api/v1/rag/providers` | List configured LLM provider status | Bearer JWT |
| **Search & RAG** | `GET` | `/api/v1/rag/statistics` | Get user RAG usage statistics | Bearer JWT |
| **Chat** | `POST` | `/api/v1/chat/session` | Create conversation session | Bearer JWT |
| **Chat** | `GET` | `/api/v1/chat/sessions` | List user conversation sessions | Bearer JWT |
| **Chat** | `GET` | `/api/v1/chat/session/{session_id}` | Get session & message history | Bearer JWT |
| **Chat** | `PUT` | `/api/v1/chat/session/{session_id}` | Rename conversation thread | Bearer JWT |
| **Chat** | `DELETE` | `/api/v1/chat/session/{session_id}` | Delete conversation thread | Bearer JWT |
| **Chat** | `POST` | `/api/v1/chat/session/{session_id}/message` | Send message (supports SSE streaming) | Bearer JWT |
| **Chat** | `POST` | `/api/v1/chat/chat` | Stream chat completion (creates/uses session) | Bearer JWT |
| **Agent** | `POST` | `/api/v1/agent/chat` | Execute bounded multi-tool agent run | Bearer JWT |
| **Agent** | `GET` | `/api/v1/agent/tools` | List available agent tools for user | Bearer JWT |
| **Agent** | `POST` | `/api/v1/agent/tools/test` | Test single agent tool execution | Bearer JWT |
| **Agent** | `GET` | `/api/v1/agent/statistics` | Get agent run/latency metrics | Bearer JWT |
| **Dashboard** | `GET` | `/api/v1/dashboard/statistics` | Aggregated workspace analytics | Bearer JWT |
| **Memories** | `POST` | `/api/v1/memories` | Store persistent user memory | Bearer JWT |
| **Memories** | `GET` | `/api/v1/memories` | List/filter user memories | Bearer JWT |
| **Memories** | `GET` | `/api/v1/memories/search` | Search stored memories | Bearer JWT |
| **Memories** | `GET` | `/api/v1/memories/{memory_id}` | Get single memory | Bearer JWT |
| **Memories** | `PATCH` | `/api/v1/memories/{memory_id}` | Update memory content/category | Bearer JWT |
| **Memories** | `DELETE` | `/api/v1/memories/{memory_id}` | Soft-delete memory | Bearer JWT |
| **Integrations** | `GET` | `/api/v1/oauth/connections` | List connected apps metadata | Bearer JWT |
| **Integrations** | `GET` | `/api/v1/oauth/{provider}/authorize` | Start OAuth consent flow (`github`, `google_drive`) | Bearer JWT |
| **Integrations** | `GET` | `/api/v1/oauth/{provider}/callback` | Provider redirect callback / SPA handoff | Session / Handoff |
| **Integrations** | `POST` | `/api/v1/oauth/{provider}/callback` | Exchange code & store encrypted tokens | Bearer JWT |
| **Integrations** | `POST` | `/api/v1/oauth/{provider}/disconnect` | Revoke connected app tokens | Bearer JWT |

</details>

---

## Project Structure

```text
Enterprise-RAG-AI-Assistant/
├── backend/
│   ├── alembic/                  # Database migrations (13 revisions, head e7f8a9b0c1d2)
│   ├── app/
│   │   ├── agents/               # LangGraph / ToolRegistry & personal app tools
│   │   ├── api/v1/endpoints/     # FastAPI route handlers
│   │   ├── config/               # Typed pydantic-settings & OpenAPI metadata
│   │   ├── core/                 # JWT, AES-GCM vault crypto, logging, exceptions
│   │   ├── db/                   # Async SQLAlchemy engine & Neon/Upstash URL helpers
│   │   ├── middleware/           # CORS, security headers, body limit, rate limiting
│   │   ├── models/               # SQLAlchemy ORM models
│   │   ├── processors/           # PDF, DOCX, TXT extraction & normalization
│   │   ├── schemas/              # Pydantic request/response contracts
│   │   ├── services/             # RAG, retrieval, embedding, R2/local storage, OAuth, chat, memory
│   │   └── tasks/                # Celery app & async document/embedding tasks
│   ├── tests/                    # Backend pytest suite (unit, security, isolation, regression)
│   ├── .env.example              # Enterprise/local backend environment template
│   ├── .env.render.example       # Cloud profile (Render Free) environment template
│   ├── Dockerfile                # Full multi-stage backend image
│   ├── requirements.txt          # Full enterprise dependencies (with PyTorch)
│   ├── requirements-render.txt   # Lightweight Render requirements (Gemini embeddings)
│   └── requirements-onnx.txt     # Optional FastEmbed ONNX requirements (no PyTorch)
├── frontend/
│   ├── src/
│   │   ├── app/                  # Next.js App Router pages (/chat, /agent, /documents, /search, /settings, ...)
│   │   ├── components/           # UI layout, timeline, and workspace components
│   │   └── lib/                  # Typed API client, auth refresh, SSE stream, OAuth UI state helpers
│   ├── tests/                    # Frontend node --test unit tests (*.test.mjs)
│   ├── .env.production           # Frontend production env template
│   ├── Dockerfile                # Multi-stage standalone Next.js image
│   └── package.json              # Node dependencies & scripts
├── .github/workflows/            # CI pipeline + GHCR Render image publishing workflow
├── docs/                         # Architecture, API, database, security & operations guides
├── docker-compose.yml            # Full 6-service local Docker stack
├── Dockerfile                    # Enterprise single-container supervisord build (PORT=7860)
├── Dockerfile.render             # Lightweight cloud Render Dockerfile (PORT=$PORT)
├── Dockerfile.onnx               # Optional FastEmbed ONNX Dockerfile
├── supervisord.conf              # Uvicorn + Celery process supervisor config
└── LICENSE                       # MIT License
```

---

## Local Installation and Setup

### Prerequisites

- **Python** `3.12+`
- **Node.js** `20+` and `npm`
- **PostgreSQL 16+** with `pgvector` extension (or Docker)
- **Redis 7+** (or Docker / Memurai / Windows Redis)

### 1. Clone and Configure Environment

```bash
git clone https://github.com/Hariom9951/Enterprise-RAG-AI-Assistant.git
cd Enterprise-RAG-AI-Assistant
```

Copy the backend template and populate your local values (never commit `backend/.env`):

```bash
cp backend/.env.example backend/.env
```

Generate cryptographic keys for `SECRET_KEY` and `ENCRYPTION_MASTER_KEY`:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 2. Start PostgreSQL (`pgvector`) & Redis

Using Docker for dependencies only, or run local Postgres/Redis instances on ports `5432` and `6379`:

```bash
docker compose up -d postgres redis
```

### 3. Backend Setup & Database Migrations

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and apply Alembic migrations:

```bash
pip install -r requirements.txt
alembic upgrade head
```

### 4. Run Backend API & Celery Worker

Terminal 1 — FastAPI API server (`http://localhost:8000`):

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Terminal 2 — Celery worker:

```bash
cd backend
# Linux / macOS
celery -A app.tasks.celery_app worker --loglevel=info

# Windows
celery -A app.tasks.celery_app worker --loglevel=info --pool=solo
```

### 5. Frontend Setup & Run

Terminal 3 — Next.js frontend (`http://localhost:3000`):

```bash
cd frontend
npm install
npm run dev
```

*(Ensure `NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1` matches your backend URL in development.)*

---

## Environment Variables

Based on [backend/.env.example](./backend/.env.example), [settings.py](./backend/app/config/settings.py), and [frontend/.env.production](./frontend/.env.production):

### Backend (`backend/.env`)

| Variable | Purpose | Required | Safe Example Placeholder |
|---|---|---|---|
| `DEPLOYMENT_PROFILE` | `enterprise` (full local) or `cloud` (512 MB profile) | Yes | `enterprise` |
| `ENVIRONMENT` | Runtime mode (`development` \| `staging` \| `production`) | Yes | `development` |
| `DEBUG` | Debug logs / SQL echo (forced `False` in `production`) | No | `false` |
| `PORT` | Server port (`8000` local, `10000` Render default) | No | `8000` |
| `WORKERS` | Uvicorn worker count (`1` in cloud profile) | No | `1` |
| `LOG_FORMAT` | `text` (local) or `json` (containers/cloud) | No | `text` |
| `DATABASE_URL` | PostgreSQL (+ `pgvector`) connection string | Yes | `postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb` |
| `MIGRATION_DATABASE_URL` | Optional direct Neon URL for Alembic when `DATABASE_URL` uses `-pooler` | No | `postgresql://user:pass@ep-direct.neon.tech/neondb?sslmode=require` |
| `REDIS_URL` | Redis URL (`redis://` local or `rediss://` TLS TCP) | Yes | `redis://localhost:6379/0` |
| `USE_CELERY_WORKER` | `true` for Celery worker, `false` for in-process `BackgroundTasks` | No | `true` |
| `MAX_CONCURRENT_INGESTION` | Concurrent in-process ingestion cap (`1` in cloud) | No | `4` |
| `SECRET_KEY` | JWT signing secret (`>= 32` chars in production) | Yes | `your_64_hex_char_secret_key_here` |
| `ENCRYPTION_MASTER_KEY` | 32-byte (`64` hex char) AES-256-GCM OAuth vault key | For OAuth | `your_64_hex_char_master_key_here` |
| `ALLOWED_ORIGINS` | Allowed CORS frontend origins (no `*` with credentials in prod) | Yes | `http://localhost:3000` |
| `ALLOW_CREDENTIALS` | Enable CORS credentials | No | `true` |
| `STORAGE_BACKEND` | `local` filesystem or `r2` (Cloudflare R2) | No | `local` |
| `STORAGE_DIR` | Local upload/temp path | No | `storage` |
| `R2_ACCOUNT_ID` | Cloudflare R2 account ID | If `r2` | `your_cloudflare_account_id` |
| `R2_ACCESS_KEY_ID` | Cloudflare R2 access key ID | If `r2` | `your_r2_access_key_id` |
| `R2_SECRET_ACCESS_KEY` | Cloudflare R2 secret access key | If `r2` | `your_r2_secret_access_key` |
| `R2_BUCKET_NAME` | Cloudflare R2 bucket name | If `r2` | `nexusai-documents` |
| `R2_ENDPOINT_URL` | Optional explicit R2 S3 endpoint override | No | `https://<account_id>.r2.cloudflarestorage.com` |
| `LLM_PROVIDER` | Primary chat/RAG provider (`gemini` or `groq`) | Yes | `gemini` |
| `GEMINI_API_KEY` | Google AI Studio / Gemini API key | Yes | `your_api_key_here` |
| `GEMINI_MODEL` | Gemini chat model identifier | No | `gemini-3.5-flash` |
| `GROQ_API_KEY` | Groq Cloud API key | Optional | `your_api_key_here` |
| `GROQ_MODEL` | Groq model identifier | No | `llama-3.3-70b-versatile` |
| `EMBEDDING_PROVIDER` | `pytorch` (`local`), `onnx`, or `gemini` | No | `pytorch` |
| `EMBEDDING_MODEL` | Embedding model name | No | `BAAI/bge-base-en-v1.5` |
| `EMBEDDING_ONNX_THREADS` | CPU thread cap for `onnx` mode | No | `1` |
| `EMBEDDING_MAX_LENGTH` | Max sequence length cap for local/ONNX | No | `512` |
| `VECTOR_DIMENSION` | Embedding vector dimensions | No | `768` |
| `OAUTH_REDIRECT_BASE_URL` | Backend public origin for OAuth callbacks (`https://` in prod) | For OAuth | `http://localhost:8000` |
| `FRONTEND_URL` | Frontend SPA origin for OAuth post-consent handoff | For OAuth | `http://localhost:3000` |
| `GITHUB_CLIENT_ID` | GitHub OAuth App Client ID | Optional | `your_github_client_id` |
| `GITHUB_CLIENT_SECRET` | GitHub OAuth App Client Secret | Optional | `your_github_client_secret` |
| `GITHUB_OAUTH_SCOPES` | GitHub OAuth scopes | No | `repo` |
| `GOOGLE_CLIENT_ID` | Google OAuth Client ID (Drive) | Optional | `your_google_client_id` |
| `GOOGLE_CLIENT_SECRET` | Google OAuth Client Secret (Drive) | Optional | `your_google_client_secret` |
| `GOOGLE_DRIVE_OAUTH_SCOPES` | Google Drive read-only scope | No | `https://www.googleapis.com/auth/drive.readonly` |

### Frontend (`frontend/`)

| Variable | Purpose | Required | Safe Example Placeholder |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | Public backend API base URL accessed by the browser | Yes | `http://localhost:8000/api/v1` |
| `API_INTERNAL_URL` | Internal backend URL for containerized SSR calls | Docker | `http://backend:8000/api/v1` |

---

## Docker Setup

[docker-compose.yml](./docker-compose.yml) defines the full 6-service local stack on bridge network `rag_network`:

- **`postgres`** (`pgvector/pgvector:pg16`, port `5432`) -> volume `postgres_data`
- **`redis`** (`redis:7-alpine`, port `6379`)
- **`backend`** (FastAPI on port `8000`, `depends_on: postgres, redis` healthy) -> volumes `backend_logs`, `rag_storage`
- **`celery_worker`** (Celery ingestion/embedding worker) -> shares `rag_storage`
- **`celery_beat`** (Daily midnight `cleanup_temp_storage` scheduler) -> shares `rag_storage`
- **`frontend`** (Next.js standalone server on port `3000`, `depends_on: backend` healthy)

### Start & Stop Commands

```bash
# Build and start all services in detached mode
docker compose up -d --build

# Run database migrations inside the backend container (if needed)
docker compose exec backend alembic upgrade head

# View logs
docker compose logs -f backend celery_worker

# Stop containers (preserves Postgres & upload volumes)
docker compose down

# Stop and delete all persistent volumes
docker compose down -v
```

---

## Deployment

> **Status:** The **Lightweight Cloud Edition (`DEPLOYMENT_PROFILE=cloud`)** is live on **Vercel** and **Render** (via GHCR `ghcr.io/hariom9951/enterprise-rag-ai-assistant:latest`), while the full **Enterprise Edition (`DEPLOYMENT_PROFILE=enterprise`)** with PyTorch, SentenceTransformers (`BAAI/bge-base-en-v1.5`), Celery, and Docker Compose remains preserved for local development and dedicated hosting. Note that Render Free services may experience cold-start delays (~30–60s) after inactivity. See [DEPLOYMENT.md](./DEPLOYMENT.md) for the complete deployment runbook.

### Lightweight Docker & GHCR Image Build

```bash
# Build Render cloud image (Gemini API embeddings, no PyTorch)
docker build -f Dockerfile.render -t nexusai-render:local .

# Test within Render Free resource caps (512 MB RAM, 0.1 CPU)
docker run --rm -p 10000:10000 --memory=512m --memory-swap=512m --cpus=0.1 \
  --env-file backend/.env.render.example nexusai-render:local

# Optional ONNX lightweight variant (FastEmbed quantized BGE)
docker build -f Dockerfile.onnx -t nexusai-onnx:local .
```

GitHub Actions workflow [publish-render-image.yml](./.github/workflows/publish-render-image.yml) automates cloud profile tests, container smoke verification, and publishing to:

```text
ghcr.io/hariom9951/enterprise-rag-ai-assistant:latest
```

### Live Free-Tier Cloud Architecture

| Component | Platform | Configuration Notes |
|---|---|---|
| **Frontend** | **Vercel** ([Live App](https://enterprise-rag-ai-assistant-tau.vercel.app)) | Root directory `frontend/`; configured with `NEXT_PUBLIC_API_URL=https://nexusai-backend-cq5i.onrender.com/api/v1`. [api.ts](./frontend/src/lib/api.ts) normalizes trailing slashes and avoids `/api/v1` duplication. |
| **Backend API** | **Render** ([API](https://nexusai-backend-cq5i.onrender.com/api/v1/) · [Docs](https://nexusai-backend-cq5i.onrender.com/docs) · [Health](https://nexusai-backend-cq5i.onrender.com/api/v1/health)) | Existing Image `ghcr.io/hariom9951/enterprise-rag-ai-assistant:latest`, Health Check `/api/v1/health`. Runs pre-start checks + `alembic upgrade head` ([startup.py](./backend/app/db/startup.py)) before single-worker Uvicorn on dynamic `$PORT`. Render Free spins down after inactivity (cold starts expected). |
| **Database** | **Neon** (Free Postgres + `pgvector`) | [url_utils.py](./backend/app/db/url_utils.py) normalizes Neon `sslmode`/`channel_binding` for `asyncpg`. Supports optional `MIGRATION_DATABASE_URL` for direct non-pooled migrations. |
| **Redis** | **Upstash Redis** (Free TLS TCP) | Configure `REDIS_URL` with the `rediss://...` TLS TCP URL (not the REST URL), as `redis.asyncio` and `OAuthStateService` Lua `GETDEL` require Redis TCP commands. |
| **Object Storage** | **Cloudflare R2** | Set `STORAGE_BACKEND=r2` + R2 credentials (`backend/.env.render.example`) for persistent binaries, or start with `STORAGE_BACKEND=local` for ephemeral initial smoke tests. |
| **LLM & Embeddings** | **Google Gemini & Groq** | `EMBEDDING_PROVIDER=gemini` (`gemini-embedding-001`) + Gemini/Groq chat APIs. |

**Production OAuth Redirect URIs:**
- GitHub OAuth App: `https://nexusai-backend-cq5i.onrender.com/api/v1/oauth/github/callback`
- Google Cloud Console (Drive): `https://nexusai-backend-cq5i.onrender.com/api/v1/oauth/google_drive/callback`

---

## Security

Security controls verified directly in source modules:

- **Password & Token Security:** `bcrypt` password hashing, anti-enumeration generic login failures, HS256 JWTs, and tracked single-use SHA-256 refresh tokens with full-family theft revocation in Redis + PostgreSQL fallback ([auth_service.py](./backend/app/services/auth_service.py), [token_revocation_service.py](./backend/app/services/token_revocation_service.py)).
- **OAuth Hardening:** CSPRNG state (`256`-bit), atomic single-use Lua `GETDEL` consumption bound to `user_id` and `provider`, RFC 7636 PKCE (`S256`) for Google Drive, strict frontend redirect origin checks, and fail-closed HTTP `503` if Redis is unavailable ([oauth_state_service.py](./backend/app/services/oauth_state_service.py)).
- **Encrypted Credential Vault:** Provider access/refresh tokens are encrypted at rest with AES-256-GCM using a dedicated `ENCRYPTION_MASTER_KEY` and associated authenticated data ([encryption.py](./backend/app/core/encryption.py)).
- **Upload & API Protections:** Extension allowlist (`.pdf`, `.docx`, `.txt`), MIME-type parity, magic-byte validation (`%PDF`, `PK\x03\x04` — bypassed only under `pytest`), `50 MB` streaming size cap, UUID disk keys, CORS origin enforcement in production, `SecurityHeadersMiddleware` (CSP, `X-Frame-Options: DENY`, `nosniff`, production HSTS), `RateLimitingMiddleware` (stricter bucket for `/auth/login`, `/auth/register`, `/auth/refresh`), and parameterized SQLAlchemy queries.
- **Agent Guardrails:** Regex prompt-injection filtering, strict per-user `user_id` ownership checks inside every tool, capped `5`-call / `60s` execution loop, and masked error outputs.

---

## Limitations

- **Supported Document Types & Size:** Only `.pdf`, `.docx`, and `.txt` uploads up to `50 MB` (`MAX_UPLOAD_SIZE_MB`) are supported; OCR for scanned image PDFs is not included.
- **Free-Tier Resource Constraints:** Render Free services provide `512 MB` RAM and spin down after 15 minutes of inactivity (~50–60s cold start), so local PyTorch/BGE embeddings must be replaced with `EMBEDDING_PROVIDER=gemini` on Render.
- **Embedding Model Consistency:** `BAAI/bge-base-en-v1.5` (`local`) and `gemini-embedding-001` (`gemini`) both emit 768-dimensional vectors, but their vector spaces are not cross-compatible — do not mix vectors from different models in the same database without re-embedding all documents.
- **External API & Redis Limits:** LLM/embedding calls are subject to Gemini and Groq free-tier rate/quota limits; Upstash Free limits (`250 MB` RAM, `500,000` commands/month) can be quickly consumed if a constantly polling Celery worker is attached to it.
- **R2 Card Requirement:** Enabling Cloudflare R2's free tier (`10 GB-month`) requires adding a payment card on file.
- **Client Token Storage:** Browser JWT access/refresh tokens are stored in `localStorage` ([auth.ts](./frontend/src/lib/auth.ts)) rather than `HttpOnly` cookies.
- **Unauthenticated Telemetry Endpoint:** `GET /api/v1/metrics` currently exposes system CPU/memory/queue stats without authentication.

---

## Verification, Measurements & Troubleshooting

### Verified CI, Container & Offline Measurements
- **GHCR Cloud Image (`Dockerfile.render`):** `118 MB` compressed (`119 MB` uncompressed); validated in GitHub Actions ([publish-render-image.yml](./.github/workflows/publish-render-image.yml)) under `--memory=512m --memory-swap=512m --cpus=0.1` against disposable `pgvector` + Redis containers (`134.9 MiB` idle, `135.1 MiB` post-request, `OOMKilled=false`).
- **Cloud Profile Import Footprint (`DEPLOYMENT_PROFILE=cloud`):** `145.4 MB` RSS in local Python 3.12 (`torch=False`, `sentence_transformers=False`, `fastembed=False`), confirming heavy ML frameworks remain unimported during startup.
- **Static & Security Checks:** `pip check` (`0` broken dependencies), `ruff check` (`0` errors), `mypy app` (`0` issues across 128 source files), and `bandit -r app/ -ll -ii` (`0` medium/high issues across 25,046 lines).
- **CI & Offline Test Suites:** GitHub Actions `Enterprise RAG CI/CD Pipeline` ([ci.yml](./.github/workflows/ci.yml)) passes backend lint/types/security/`pytest -n auto`, frontend lint/build, and enterprise container build/vulnerability scan; local isolated runs pass `654` backend tests (`3` `TEST_POSTGRES_URL`-gated pgvector tests skipped) and `56/56` frontend unit tests + Next.js production build across all 15 routes.
- **Verification Scope:** Automated CI and container smoke tests do not constitute an independent audit of every live production feature, third-party integration, or security property on the deployed Render/Vercel endpoints.

### Common Troubleshooting
- **Cold-start delay / HTTP 502–503 from Render or Neon:** Render Free spins down after 15 minutes idle and Neon scales to zero after 5 minutes; retry after ~30–60s (`startup.py` automatically retries DB checks cleanly).
- **Empty search results after switching embedding providers:** Run `GET /api/v1/documents/embedding-compatibility` and `POST /api/v1/documents/reindex` so chunks are re-embedded with the active model.
- **Documents marked `FAILED` after Render restart:** In-process `BackgroundTasks` are non-durable across restarts (`recover_interrupted_documents()` marks stale tasks `FAILED` safely). Trigger `POST /api/v1/documents/{id}/reprocess` to resume idempotently.
- **OAuth returns `503`:** Verify Upstash `REDIS_URL` uses the `rediss://` TLS TCP endpoint and `ENCRYPTION_MASTER_KEY` is a 64-hex-char secret.

---

## Roadmap

### Implemented
- Multi-tenant JWT authentication with refresh-token rotation & revocation
- PDF/DOCX/TXT ingestion, chunking, `pgvector` HNSW hybrid search + RRF + reranking
- Streaming RAG chat (Gemini & Groq), conversation persistence, and grounded citations
- Bounded LangGraph/ToolRegistry AI Agent Workspace
- GitHub & Google Drive OAuth 2.0 integrations with AES-256-GCM vault encryption
- Persistent User Memory CRUD + semantic/keyword retrieval
- Dual storage/embedding/background-task adapters (`local`/`r2`, `local`/`gemini`, Celery/`BackgroundTasks`)
- Lightweight cloud deployment on Vercel & Render backed by GHCR (`ghcr.io/hariom9951/enterprise-rag-ai-assistant:latest`)

### In Progress
- End-to-end live verification of every feature, OAuth callback, and quota path across the deployed Render/Vercel endpoints
- Capturing UI screenshots/walkthrough assets for documentation

### Planned
- Complete Gmail and LinkedIn OAuth/tool activation (currently `501` stubs)
- Migrate browser JWT persistence to `HttpOnly` cookies
- Add OCR support for scanned PDFs and protect `/api/v1/metrics` behind admin auth or proxy rules

---

## Contributing

Contributions follow the branch naming, Conventional Commits, and PR guidelines in [CONTRIBUTING.md](./CONTRIBUTING.md):

1. **Fork** the repository on GitHub.
2. **Create a branch** using an explicit prefix (`feature/`, `bugfix/`, `hotfix/`, `docs/`, `refactor/`).
3. **Make changes** while keeping edits scoped and covered by offline tests.
4. **Run local quality checks & tests:**
   ```bash
   # Backend (from backend/)
   ruff check app tests
   mypy app
   pytest -q
   ```
   ```bash
   # Frontend (from frontend/)
   npm run lint
   npx tsc --noEmit
   npm test -- --watchAll=false
   ```
5. **Submit a Pull Request** against `main`.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for full details (`Copyright (c) 2026 Hariom9951`).

---

## Author

Developed by **Hariom9951** — [GitHub Profile](https://github.com/Hariom9951) · [Repository](https://github.com/Hariom9951/Enterprise-RAG-AI-Assistant)
