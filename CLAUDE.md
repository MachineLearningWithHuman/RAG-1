# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. User-facing setup and usage docs are in `README.md`; this file covers what you need to change the code safely.

## Project

Multi-tenant RAG system. FastAPI backend (`app/api/main.py`) with JWT auth, RBAC and tenant isolation; an ingestion worker (`app/workers/ingestion_worker.py`) that indexes uploads from a PostgreSQL job queue; Streamlit UI (`app/ui/streamlit_app.py`); Ollama (`llama3.1:8b`, `nomic-embed-text`) for LLM and embeddings; Qdrant for hybrid (dense + BM25) vectors; PostgreSQL as the source of truth for tenants, users, sessions, documents, versions, ingestion jobs, feedback, evaluations and audit events. Deployed with Docker Compose behind Nginx (`deployment/`), monitored with Prometheus, evaluated with RAGAS (judge `RAGAS_JUDGE_MODEL`, schema-constrained, temperature 0; recorded in the snapshot), released through an MLflow-recorded gate.

## Environment

- Windows. Python **3.14** venv at `.venv/` (not 3.15: `fastembed` → `onnxruntime` has no Windows 3.15 build). Call `.venv/Scripts/python.exe` directly or activate the venv. Only Windows PowerShell 5.1 is installed (no `pwsh`).
- `requirements.txt` is a Windows `pip freeze` (CRLF). Linux builds (`Dockerfile.api`, CI) drop `pywin32` and `python-magic-bin`, add `python-magic==0.4.27` plus apt `libmagic1`, and use `--extra-index-url https://download.pytorch.org/whl/cpu` for CPU torch. Version constraints that matter: `ragas>=0.4.4`, `qdrant-client==1.15.1`, `huggingface-hub<2.0`.
- Git repository; remote `origin` is https://github.com/MachineLearningWithHuman/RAG-1 (public). Commit or push only when asked.
- Runtime config is in `.env` (git-ignored; never print or commit it). `.env.example` lists every variable. Required: `JWT_SECRET_KEY` (import-time error without it), `DATABASE_URL`, `CORS_ALLOWED_ORIGINS` (startup RuntimeError if it contains `*`). `EVALUATION_TENANT_ID` is the dedicated synthetic `rag-eval` tenant. `LANGSMITH_ENDPOINT` must match the account region (`https://aws.api.smith.langchain.com`).
- **Use `127.0.0.1`, not `localhost`,** in local URLs (`DATABASE_URL`, `QDRANT_URL`, `OLLAMA_BASE_URL`, `API_URL`): Windows tries IPv6 first and every new connection waits seconds.
- **Secrets from files:** `app/__init__.py` calls `app/core/secrets.py:load_secret_files()` before anything else. For `JWT_SECRET_KEY`, `POSTGRES_PASSWORD`, `LANGSMITH_API_KEY` and `METRICS_BEARER_TOKEN`, `<NAME>_FILE` sets `<NAME>` from a file, and `POSTGRES_PASSWORD` is inserted into a password-less `DATABASE_URL`.
- **Settings:** typed settings live in `app/core/config.py` (frozen `settings` dataclass).
  - `APP_ENV` (`development`/`staging`/`production`; falls back to `APP_ENVIRONMENT`), `DEBUG`, `LOG_LEVEL`.
  - Models: `LLM_MODEL` (from `GENERATOR_MODEL`, else `LLM_MODEL`), `EMBEDDING_MODEL`, `RERANKER_MODEL`, `OLLAMA_BASE_URL`.
  - Timeouts: `QDRANT_TIMEOUT_SECONDS` (10), `OLLAMA_TIMEOUT_SECONDS` (60), `POSTGRES_CONNECT_TIMEOUT_SECONDS` (5), `QUERY_DEADLINE_SECONDS` (90), `QUERY_REWRITE_TIMEOUT_SECONDS`, `QUERY_ROUTING_TIMEOUT_SECONDS`.
  - Pipeline flags: `QUERY_REWRITE_ENABLED` (true), `QUERY_ROUTING_ENABLED` (false), `CONTEXT_COMPRESSION_ENABLED` (true), `REQUIRE_CITATIONS` (true), `PII_REDACTION_ENABLED` (true: context and answer), `PII_REDACT_AT_INGESTION` (true).
  - Ingestion worker, readiness, `/metrics` access, and `LLM_PRICE_*_USD_PER_MTOK` (hosted models only).
  - `_positive_int` / `_optional_float` validate at import time. New settings belong here; older code still calls `os.getenv` directly.
  - Tests override a setting with `monkeypatch.setattr(module, "settings", dataclasses.replace(...))`.
  - The end of `config.py` calls `validate_langsmith_config()` (raises when tracing is on without a key; hides trace content by default).

## Local services

`deployment/docker-compose.yml` (project name `deployment`, so the existing volumes `deployment_postgres_data` / `deployment_qdrant_data` are reused) defines nginx, frontend, api, worker, postgres (17), qdrant (v1.18.3) and prometheus. `docker-compose.override.yml` (development only, applied automatically in that folder) publishes Postgres `127.0.0.1:5433`, Qdrant `127.0.0.1:6333/6334` and Prometheus `127.0.0.1:9090`.

- Data services only, for a local uvicorn: `docker compose -f deployment/docker-compose.yml -f deployment/docker-compose.override.yml up -d postgres qdrant`.
- Whole stack: `cd deployment; docker compose up -d` → UI `http://localhost/`, API `http://localhost/api/...`. Secrets must exist in `deployment/secrets/` (`postgres_password.txt` = `raguser`, `jwt_secret_key.txt`, `metrics_bearer_token.txt`; git-ignored).
- Containers `rag-postgres`, `rag-qdrant`, `rag-nginx`, `rag-prometheus`; `api` and `worker` have no fixed names (scalable). Quick SQL: `docker exec rag-postgres psql -U raguser -d ragdb -c "..."`.
- A native Windows `postgresql-x64-17` service owns 5432 and fails auth: always 5433.
- Ollama runs on the host at `localhost:11434` (containers: `host.docker.internal`). MLflow: `mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns`.
- The Qdrant server is newer than the pinned client: the compatibility warning is expected.
- Networks: `public` (nginx), `backend` (internal: nginx, frontend, api), `data` (internal: api, worker, postgres, qdrant), `egress` (api, worker → host Ollama, model downloads), `monitoring` (internal: prometheus, api, worker). Never give the frontend access to `data`.

## Commands

Run everything from the project root. Anything that imports `app` must be run as a module (`python -m scripts.x`); `python scripts/x.py` fails with `No module named 'app'`. `scripts/check_environment.py` and `scripts/deployment_preflight.py` are the exceptions (no `app` import).

- API: `.venv/Scripts/python.exe -m uvicorn app.api.main:app --reload --port 8000`. Worker: `python -m app.workers.ingestion_worker` (`--once` drains the queue and exits). Without a worker, uploads stay `queued`.
- UI: `.venv/Scripts/python.exe -m streamlit run app/ui/streamlit_app.py` (uses `API_URL`, default `http://api:8000`; `.env` sets `http://localhost:8000`).
- Tables: `python -m app.database.init_all` (every table, including `ingestion_jobs`, which the older `init_db`/`init_auth`/`init_feedback`/`init_evaluation` do not create). Idempotent `create_all`, no Alembic: new columns need a manual `ALTER TABLE`.
- First admin and tenant (interactive): `python -m scripts.create_admin`; more users: `python -m scripts.create_user`, or the UI / `POST /users`.
- Evaluation tenant: `python -m scripts.setup_evaluation_tenant [--ingest data/evaluation/corpus]` (needs `EVALUATION_ADMIN_EMAIL`/`PASSWORD`).
- Tests: `python -m pytest -q` (`pytest.ini`: `pythonpath = .`, `testpaths = tests`); one file: `python -m pytest tests/security/test_user_management.py -v`. Integration (opt-in): `RUN_INTEGRATION_TESTS=1 API_BASE_URL=http://localhost/api python -m pytest tests/integration -v`.
- Evaluation: `python -m scripts.run_evaluation [--save-baseline] [--limit N]` → `reports/evaluation/runs/<id>.json` + `latest.json`. Compare: `python -m scripts.compare_experiments BASE.json CAND.json`. Release: `python -m scripts.validate_release [--evaluate] [--skip-security-tests]` (`scripts.run_rag_experiment` is an alias). Exit codes: 0 pass/approved, 1 fail/rejected.
- Deployment: `python scripts/deployment_preflight.py`; `cd deployment; docker compose config --quiet; docker compose build; docker compose up -d`.
- Older evaluation scripts still exist: `python -m app.evaluation.evaluate_retrieval`, `evaluate_ragas`, `evaluate_routing`, `evaluate_orchestration`, and `python -m scripts.run_quality_gate`.

## Architecture

**Ingestion** (`POST /ingest` → `app/database/ingestion_service.py` → job → `app/workers/ingestion_worker.py` → `app/ingestion.py`):
1. Uploads are validated by `app/security/file_validation.py` (extension, 20 MB, content signature) and stored under `UPLOAD_STORAGE_DIR` (`data/uploads`; in Compose the `uploaded-documents` volume shared by api and worker).
2. The service locks the tenant's document row by filename (`FOR UPDATE`), creates a `DocumentVersion` with `max(version) + 1` and an `IngestionJob`; 202 + `job_id`. `Idempotency-Key` replays the original job. Identical indexed content returns 200 without a job.
3. Workers claim jobs atomically with leases and heartbeats (`app/workers/job_claiming.py`, `heartbeat.py`, `job_recovery.py`, `job_ownership.py`); expired leases are recovered; up to `INGESTION_MAX_ATTEMPTS`.
4. Loading `.txt/.pdf/.docx/.csv`, PII redaction of the parsed text (`split_documents`, before splitting; `PII_REDACT_AT_INGESTION`), splitting 500/100 with `add_start_index`, upserting into `enterprise_knowledge_hybrid` (dense `""` + sparse `"langchain-sparse"`). Chunk metadata: `tenant_id`, `owner_user_id`, `document_id`, `document_version`, `source`, `chunk_index`. Point IDs are SHA-256 truncated to a UUID. A failed version's points are deleted.
5. `run_ingestion()` (bulk load from `data/raw`) deliberately raises: tenant and owner must come from the authenticated user.

**Query** (`POST /query` → `app/generation.py:RAGGeneration.ask` → `app/retrieval/orchestrator.py:AdvancedRetrievalOrchestrator`):
1. Rewrite (`query_rewriter.py`, with `conversation_history`) → route (`query_router.py` + `rule_router.py`, off by default) → retrieve (`retrieval_dispatcher.py`: dense / sparse / hybrid / multi-query RRF / metadata-filtered; or `HybridRetriever` directly) → `drop_foreign_documents` tenant guard → cross-encoder rerank (`reranking.py`) → contextual compression (`contextual_compression.py`) → PII redaction of each chunk (`redact_and_record(stage="context")`) → bounded context → generation → `enforce_grounding` (uncited or invalid citations → `ABSTENTION`; "cannot share personal information" → `PII_REFUSAL`, abstained) → PII redaction of the answer (`stage="answer"`, sets `pii_redacted`).
2. Every retrieval path filters Qdrant on `build_tenant_filter(tenant_id)` AND `build_active_version_filter(...)`; metadata-filtered retrieval resolves the filename against the tenant's PostgreSQL documents first and fails closed. Fallbacks never drop these filters.
3. The prompt is `prompts/<PROMPT_VERSION>.txt` (`RAG_PROMPT_VERSION`, default `rag_prompt_v2`, which adds the personal-information rules; v1 is kept for comparison), loaded by `app/observability/prompt_versioning.py`; its SHA-256 (CRLF-normalised) identifies it everywhere.
4. The chain is `PROMPT | llm` (no output parser): the message's `usage_metadata` feeds `app/observability/llm_usage.py` (token metrics; cost only for hosted models with prices).
5. **PII** (`app/security/pii.py`): `redact_pii(text) -> (text, {entity: count})` is regex-based (email, phone with digit/group checks, Luhn-checked card, SSN/Aadhaar/PAN, profile URLs, labelled DOB/address/salary) and returns `[REDACTED_<ENTITY>]` tags; `redact_and_record` also counts `rag_pii_redactions_total{stage, entity}`. `/query` returns `retrieved_contexts` to admins only.
6. `ask()` wraps `_ask()` in a LangSmith root trace `enterprise_rag_query` (`app/observability/langsmith_config.py`: content hidden, opaque HMAC tenant reference, no text in metadata).

**Timeouts and the deadline**:
- **One Qdrant client:** `app/ingestion.py:client` (settings URL and timeout). `get_hybrid_vector_store()`, `HybridRetriever` and `main.get_qdrant_client()` all return it. Don't create another.
- **Ollama timeout:** `ChatOllama` silently ignores `timeout=`; pass `client_kwargs={"timeout": ...}`.
- **Postgres engine** (`app/database/connection.py`): `pool_size=10`, `max_overflow=20`, `pool_pre_ping`, `connect_timeout`.
- **`/query`** is `async`; the pipeline runs in `asyncio.to_thread` inside `request_deadline(settings.QUERY_DEADLINE_SECONDS)`. Blocking work must stay in the thread. A `TimeoutError` is audited with `reason: timeout`, caught before the generic `except Exception`, and becomes 504. Ollama/Qdrant outages raise `DependencyUnavailable` → 503 (`app/generation_service.py`).

**Exception handlers** (`app/api/exception_handlers.py`): `RAGException` → 503 for `DEPENDENCY_UNAVAILABLE`, else 500; `TimeoutError` → 504; other `Exception` → 500. Body `{"error": {"code", "message"}}`, never internal details. Plain `HTTPException`s still return `{"detail": ...}`.

**Health**: `/health` = `/health/live` (process only, never dependencies); `/ready` = `/health/ready` (PostgreSQL, Qdrant, Ollama, cached `READINESS_CACHE_SECONDS`). `/metrics` needs `Authorization: Bearer METRICS_BEARER_TOKEN` or a loopback client; Nginx returns 404 for `/api/metrics`.

**Auth** (`app/security/`):
- **Access tokens** (`jwt.py`): HS256, 15 min, claims `sub, tenant_id, sid, jti, iat, exp, type`.
- **Per-request checks** (`dependencies.py:_authenticate`): signature, `jti` not revoked, session `sid` active, user and tenant active; returns `{id, email, tenant_id, role}` with the role read from the DB.
- **Refresh tokens** (`sessions.py`, `refresh_tokens.py`): opaque, SHA-256 hashed, rotated under `FOR UPDATE`; reuse revokes the family.
- **RBAC** (`permissions.py`): admin/editor/viewer; guards `require_admin`, `require_editor`, `require_viewer`, `require_rag_access`; denials audited. `app/api/user_schemas.py:Role` must match `ROLE_PERMISSIONS`.
- Login is rate-limited 5/minute (`slowapi`). Route decorators go router first, then `@limiter.limit`, and the function takes `request: Request`. In Docker, uvicorn runs with `--proxy-headers --forwarded-allow-ips=*` (the API port is never published).

**Routers**: `auth_routes.py`, `user_routes.py`, `audit_routes.py`; document, ingestion-job, query, feedback, health and metrics routes in `main.py`. Middleware order: `SecurityHeadersMiddleware`, CORS, request observability (`X-Request-ID`).

**Audit** (`app/security/audit.py:record_audit_event`): own DB session, never raises, strips detail keys containing password, token, secret, authorization, api_key, cookie, question, prompt or content.

**Evaluation and release** (`app/evaluation/`, `app/observability/`, `app/release/`, `scripts/`):
- `scripts/run_evaluation.py` is the composition root for `EvaluationOrchestrator` (`app/evaluation/orchestrator.py`): validate → load → run (`RAGGenerationAdapter`) → RAGAS (`ragas_evaluator.py`, collections API, one event loop) → aggregate (adds `citation_validity`, `abstention_correctness`, `latency_ms`, `latency_p95_ms`, `error_rate`) → `RegressionDetector` vs baseline → quality gate → report with a `reproducibility` snapshot (`app/release/manifest.py:reproducibility_snapshot`). Failed samples are failures, never missing data.
- Golden dataset `data/evaluation/golden_dataset.jsonl` (v2.1, 25 answerable + 9 unanswerable, 3 of them `personal_information` refusals against the fictitious `supplier_contacts.txt`) over the synthetic corpus `data/evaluation/corpus/` in tenant `rag-eval`.
- `app/observability/evaluation_contract.py` (`RAGEvaluationMetrics.from_report`) → `release_gate.py:evaluate_release` (thresholds from `quality_gate.DEFAULT_THRESHOLDS`, ≥20 samples, p95 and error-rate SLOs; missing = fail).
- `experiment_comparison.py`: same-dataset check, configuration diff, Phase 22 tolerances (`RegressionPolicy`), paired bootstrap CI.
- `app/release/manifest.py:check_integrity` compares `config/rag_release.json` (placeholders `RECORD_ACTUAL_*` are filled; real values are pins), the report's snapshot and the live system (clean git tree under app/scripts/prompts/config, digests, hashes, embedding dimension vs Qdrant collection).
- `app/release/policy.py:decide_release` combines absolute quality, regression (first release may be `baseline_created`; never once `reports/releases/production.json` exists), integrity, evaluation status and security tests (`run_security_tests`: skipped = fail).
- `app/release/pipeline.py:execute_release_pipeline` logs the candidate to MLflow (`experiment_tracker.log_release_experiment`, tag `release_status=pending`), then `record_promotion` sets the decision; writes `reports/releases/<release_id>/<evaluation_id>.json` and, when approved, `production.json`. Raises `ReleaseRejected`.

## Security rules (do not regress)

- **Tenant isolation is separate from RBAC.** Every document query, deletion, listing, job read and Qdrant search or delete must filter by `current_user["tenant_id"]`.
  - Never take `tenant_id` from a request body, query string or uploaded file. Offline scripts use `EVALUATION_TENANT_ID` (`app/evaluation/tenant.py`), never a default.
  - Return 404 (not 403) for other tenants' resources.
  - Fallbacks (rerank, sparse, routing, compression) must never bypass the tenant or active-version filter.
- **Personal information:** keep all three redaction points (ingestion, context before the LLM, answer). Never return raw chunk text to non-admins, and never record a redacted value: entity types and counts only. A new output path for document text must redact too.
- **Never log, audit, trace or put in metrics labels** passwords, JWTs, refresh tokens, API keys, document contents, raw question text or tenant IDs. Record lengths and counts; tenants in traces only via `tenant_reference()`.
- **Refresh tokens** go in request bodies only, never in URLs.
- **CORS:** no `allow_origins=["*"]`.
- **Secrets** stay in `.env` or `deployment/secrets/`; never in images, Compose files, the release manifest or MLflow.
- **Error responses** never include exception text or stack traces.
- **Containers:** never publish the API, PostgreSQL or Qdrant ports in the base Compose file; data services stay on internal networks.
- **CI:** the self-hosted `release-gate` job must never run for pull requests (public repo).

## Tests

- `tests/` unit tests; `tests/conftest.py` disables LangSmith tracing for every test (tracing tests use a mock client via `tracing_context`).
- `tests/security/`: end-to-end with **real** Postgres rows (two tenants `sectest-a/b-<suffix>`, admin/editor/viewer, a tenant-B document, tokens bound to real sessions); teardown deletes everything; skipped if Postgres is down. Don't mock away the tenant filter.
- `tests/integration/` (opt-in `RUN_INTEGRATION_TESTS=1`): against a running deployment; creates two `inttest-*` tenants through PostgreSQL, logs in through the API, uploads, waits for the worker, checks PostgreSQL/Qdrant/answers/isolation/abstention/feedback, then deletes everything (Qdrant points by tenant filter, rows, jobs). The uploaded file itself stays in the uploads volume.
- `tests/test_release.py` uses a temporary sqlite MLflow store (`monkeypatch.setattr(mlflow_config, "TRACKING_URI", ...)`).
- `tests/security/test_query_deadline.py` replaces `main.get_rag_service` with a hanging stub (deadline 1 s, expects 504).
- Async tests use `@pytest.mark.asyncio`. Never name a helper `test_*`; name test route handlers like `failing_endpoint`.
- Stub chains in tests return plain strings; `RAGGeneration._ask` accepts a string or an `AIMessage`.

## Known gaps

`/feedback` and `/feedback/analytics` are unauthenticated and not tenant-scoped. No Alembic migrations. Tenants are created only by `scripts.create_admin` / `scripts.setup_evaluation_tenant`. Failed logins for unknown emails are audited with a null tenant. The RAGAS judge is the generator model (noisy scores). Through Nginx, UI logins share the frontend's address for rate limiting, and `/docs` breaks under `/api/`. `app/hybrid_retrieval.py` and `scripts/ingest_hybrid.py` are legacy, unfiltered paths (no tenant filter, no PII redaction): don't import them. PII redaction is regex-only: no names, no unlabelled addresses; documents indexed before it keep PII in Qdrant until re-uploaded (query-time redaction still covers them). `tests/reliability/test_worker_recovery.py::test_killed_worker_job_is_recovered_and_fenced` is timing-sensitive and fails intermittently (independently of recent changes). `tests/security/test_audit.py` is empty.
