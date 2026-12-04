# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. User-facing setup and usage docs are in `README.md`; this file covers what you need to change the code safely.

## Project

Multi-tenant RAG system. FastAPI backend (`app/api/main.py`) with JWT auth, RBAC and tenant isolation; Streamlit UI (`app/ui/streamlit_app.py`); Ollama (`llama3.1:8b`, `nomic-embed-text`) for LLM and embeddings; Qdrant for hybrid (dense + BM25) vectors; PostgreSQL as the source of truth for tenants, users, sessions, documents, versions, feedback, evaluations and audit events.

## Environment

- Windows. Python **3.14** venv at `.venv/` (not 3.15: `fastembed` → `onnxruntime` has no Windows 3.15 build). Call `.venv/Scripts/python.exe` directly or activate the venv. Only Windows PowerShell 5.1 is installed (no `pwsh`).
- `requirements.txt` is currently a UTF-16 `pip freeze` dump (includes Windows-only pins such as `pywin32`). Some installed packages the code needs: `pwdlib`, `slowapi`, `sentence-transformers`, `PyJWT`, `fastembed`, `tenacity`, `pytest-cov`, `pytest-asyncio` (for `@pytest.mark.asyncio` tests). Version constraints that matter: `ragas>=0.4.4` (0.4.3 breaks on a vertexai import), `qdrant-client==1.15.1`, `huggingface-hub<2.0`.
- Not a git repository yet.
- Runtime config is in `.env` (git-ignored; never print or commit it). `.env.example` lists every variable. Required: `JWT_SECRET_KEY` (import-time error without it), `DATABASE_URL`, `CORS_ALLOWED_ORIGINS` (startup RuntimeError if it contains `*`). `EVALUATION_TENANT_ID` is the tenant the offline evaluation scripts search. `LANGSMITH_ENDPOINT` must match the account region (this account: `https://aws.api.smith.langchain.com`).
- **Settings:** typed settings live in `app/core/config.py`, which exposes a frozen `settings` dataclass.
  - It holds `QDRANT_URL`, `QDRANT_TIMEOUT_SECONDS` (10), `OLLAMA_TIMEOUT_SECONDS` (60), `DATABASE_URL`, `POSTGRES_CONNECT_TIMEOUT_SECONDS` (5) and `QUERY_DEADLINE_SECONDS` (90).
  - `_positive_int` validates the integers and raises at import time on bad values.
  - New settings belong here. A lot of older code still calls `os.getenv` directly.
  - Tests override a setting with `monkeypatch.setattr(module, "settings", dataclasses.replace(...))`.

## Local services

```
docker compose -f deployment/docker-compose.yml up -d
```

- Qdrant `http://localhost:6333` (gRPC 6334), container `rag-qdrant`. The server is 1.18.x, newer than the pinned client, so a compatibility warning is expected.
- Postgres 17 on **host port 5433** (a native Windows `postgresql-x64-17` service owns 5432 and fails auth), db `ragdb`, user `raguser`, container `rag-postgres`. Quick SQL: `docker exec rag-postgres psql -U raguser -d ragdb -c "..."`.
- Ollama runs on the host at `localhost:11434`, not in Docker.
- Volumes `deployment_qdrant_data`, `deployment_postgres_data` (`down -v` deletes them).

## Commands

Run everything from the project root. Anything that imports `app` must be run as a module (`python -m scripts.x`); `python scripts/x.py` fails with `No module named 'app'`. `scripts/check_environment.py` is the exception (no `app` import).

- API: `.venv/Scripts/python.exe -m uvicorn app.api.main:app --reload --port 8000`
- UI: `.venv/Scripts/python.exe -m streamlit run app/ui/streamlit_app.py` (quality dashboard: `app/ui/quality_dashboard.py`)
- Create tables (idempotent `create_all`, no Alembic): `python -m app.database.init_db`, `init_auth`, `init_feedback`, `init_evaluation`. Adding a column to an existing table needs a manual `ALTER TABLE`.
- First admin and tenant (interactive): `python -m scripts.create_admin`; more users: `python -m scripts.create_user`, or the UI / `POST /users`.
- Tests: `python -m pytest -v` (`pytest.ini` sets `pythonpath = .`, `testpaths = tests`); one file: `python -m pytest tests/security/test_user_management.py -v`; coverage: `--cov=app --cov-report=term-missing`.
- Evaluation: `python -m app.evaluation.evaluate_retrieval`, `python -m app.evaluation.evaluate_ragas` (reports to `data/processed/`), `python -m scripts.run_quality_gate` (reads `evaluation_results/metrics.json`; exit 0 pass / 1 fail / 2 missing).
- Live smoke test against a running API: `python -m scripts.audit_smoke_test`.

## Architecture

**Ingestion** (`POST /ingest` → `app/database/ingestion_service.py` → `app/ingestion.py:ingest_file`):
1. Uploads are validated by `app/security/file_validation.py` (extension, 20 MB, content signature).
2. The service locks the tenant's document row by filename (`FOR UPDATE`) and creates a `DocumentVersion` with `max(version) + 1`.
3. `ingest_file` loads `.txt/.pdf/.docx/.csv`, splits 500/100 with `add_start_index`, and upserts into the Qdrant collection `enterprise_knowledge_hybrid` (dense + `FastEmbedSparse` BM25).
4. Chunk metadata carries `tenant_id`, `owner_user_id`, `document_id` and `document_version`.
5. Point IDs are SHA-256 hashes truncated to a UUID (Qdrant rejects other string IDs).
6. If a version fails, its points are deleted.

`run_ingestion()` (bulk load from `data/raw`) deliberately raises. Ingestion goes through the API so tenant and owner come from the authenticated user.

**Query** (`POST /query` → `app/generation.py:RAGGeneration.ask` → `app/reranking.py` → `app/retrieval/hybrid_retrieval.py:HybridRetriever`):
1. Retrieval filters Qdrant on `build_tenant_filter(tenant_id)` AND `build_active_version_filter(...)` (`app/retrieval/active_version_filter.py`).
2. The active versions come from Postgres (`app/database/active_versions.py`, tenant-scoped).
3. 10 candidates → cross-encoder rerank to `top_k` → LLM.
4. Each stage is wrapped in `measure_time("hybrid_retrieval" | "cross_encoder_reranking" | "llm_generation")`.

**Timeouts and the deadline**:
- **One Qdrant client:** `app/ingestion.py:client` is built with `settings.QDRANT_URL` and `QDRANT_TIMEOUT_SECONDS`. `get_hybrid_vector_store()` (and so `HybridRetriever`) and `main.get_qdrant_client()` all return this same client. Don't create another.
- **Ollama timeout:** `ChatOllama` has no `timeout` field and silently ignores one. The timeout goes in `client_kwargs={"timeout": ...}`, as in `app/generation.py`.
- **Postgres engine** (`app/database/connection.py`): `pool_size=10`, `max_overflow=20`, `pool_pre_ping`, and `connect_args={"connect_timeout": ...}`.
- **`/query` endpoint:**
  - It is `async`. The whole pipeline runs in `asyncio.to_thread` inside `app/core/deadline.py:request_deadline(settings.QUERY_DEADLINE_SECONDS)`.
  - `asyncio.timeout` cannot interrupt blocking calls on the event loop, so blocking work must stay in the thread.
  - A `TimeoutError` is audited with `reason: timeout` and re-raised.
  - It is caught before the generic `except Exception`, which would otherwise turn it into a 500.
  - Audit writes in this endpoint also go through `asyncio.to_thread`.

**Exception handlers** (`app/api/exception_handlers.py:register_exception_handlers`, called in `main.py`):
- `RAGException` (`app/core/exceptions.py`) → 503 for `DEPENDENCY_UNAVAILABLE`, 500 otherwise.
- `TimeoutError` → 504 `REQUEST_TIMEOUT`.
- Any other `Exception` → 500 `INTERNAL_SERVER_ERROR`.
- These handlers return `{"error": {"code", "message"}}` and never internal details. Plain `HTTPException`s still return `{"detail": ...}`.

**Resilience helpers not yet wired in**:
- `app/core/retry.py` (tenacity), `app/retrieval/resilient_qdrant.py`, `app/database/resilient_repository.py` and `app/core/dependency_health.py` aren't imported by any endpoint.
- The last two import `app.database.session`, which doesn't exist (use `app.database.connection`). Fix that before importing them.

`app/hybrid_retrieval.py` and `scripts/ingest_hybrid.py` are legacy, unfiltered paths. Don't import them.

**Auth** (`app/security/`):
- **Access tokens** (`jwt.py`): HS256, 15 min, claims `sub, tenant_id, sid, jti, iat, exp, type`.
- **Per-request checks** (`dependencies.py:_authenticate`): signature, `jti` not in `revoked_tokens`, session family `sid` active (`sessions.is_session_active`), user and tenant active. It returns the user dict `{id, email, tenant_id, role}`, with the role read from the DB, so role changes apply immediately.
- **Refresh tokens** (`sessions.py`, `refresh_tokens.py`): opaque and stored only as SHA-256 hashes. They rotate on each use, with the row locked `FOR UPDATE`. Reusing a rotated token revokes the whole family.
- **RBAC** (`permissions.py`): `ROLE_PERMISSIONS` maps admin/editor/viewer. The guards are `require_admin` (`user:manage`), `require_editor` (`document:upload`), `require_viewer` (`document:read`) and `require_rag_access` (`rag:query`), and denials are audited. `app/api/user_schemas.py` has a `Role` Literal that must stay in step with `ROLE_PERMISSIONS`.
- Login is rate-limited at 5/minute (`slowapi`, `app/security/rate_limit.py`). Route decorators go router first, then `@limiter.limit`, and the function must take `request: Request`.

**Routers**: `auth_routes.py` (`/auth/*`), `user_routes.py` (`/users`, admin), `audit_routes.py` (`/audit/events`, admin). Document, query and feedback routes live in `main.py`. Middleware order: `SecurityHeadersMiddleware`, CORS, then the request-observability middleware that sets the `X-Request-ID` context var (`app/observability/context.py`).

**Audit** (`app/security/audit.py:record_audit_event`): writes in its own DB session and never raises. It strips detail keys containing password, token, secret, authorization, api_key, cookie, question, prompt or content.

**UI** (`app/ui/streamlit_app.py`): a sign-in form posts to `/auth/login`. Tokens live only in `st.session_state.auth`. `api_request()` attaches the bearer token and, on a 401, refreshes once and retries before sending the user back to sign-in. Admins get a "User management" view backed by `/users`. Role-based hiding in the UI is cosmetic; the API enforces every check.

## Security rules (do not regress)

- **Tenant isolation is separate from RBAC.** Every document query, deletion, listing and Qdrant search or delete must filter by `current_user["tenant_id"]`.
  - Never take `tenant_id` from a request body, query string or uploaded file.
  - Return 404 (not 403) for other tenants' resources.
- **Never log or audit** passwords, JWTs, refresh tokens, API keys, document contents or raw question text. Record lengths and counts instead.
- **Refresh tokens** go in request bodies only, never in URLs.
- **CORS:** no `allow_origins=["*"]`.
- **Secrets** stay in `.env`.
- **Error responses** never include exception text or stack traces. Use the exception handlers or a fixed `detail` message.

## Tests

- `tests/` holds unit tests.
- `tests/security/` holds end-to-end tests that use **real** Postgres rows, not mocks:
  - `conftest.py` creates two tenants (`sectest-a/b-<suffix>`) with admin, editor and viewer users and a tenant-B document, and mints tokens bound to real sessions.
  - Teardown deletes everything in those tenants, including users created through the API.
  - The tests are skipped if Postgres is down.
  - Don't mock away the tenant filter.
- `tests/security/test_query_deadline.py` replaces `main.get_rag_service` with a hanging stub and sets the deadline to 1 second, then expects a 504 through the real authentication and audit code.
- Async tests (`tests/test_deadline.py`) use `@pytest.mark.asyncio`.
- Never name a helper function in a test file `test_*`: pytest collects it as a test. Route handlers in test apps should be named like `failing_endpoint`.
- The tenant-B test document has no Qdrant chunks, so retrieval-layer isolation is not covered by pytest.
- `tests/security/test_audit.py` is empty.
- `tests/workflows/rag-quality.yml` is a CI template that GitHub won't pick up until it is moved to `.github/workflows/`.

## Known gaps

`/feedback` and `/feedback/analytics` are unauthenticated and not tenant-scoped. There are no Alembic migrations. Tenants can only be created with `scripts.create_admin`. Failed logins for unknown emails are audited with a null tenant, so no tenant admin sees them.
