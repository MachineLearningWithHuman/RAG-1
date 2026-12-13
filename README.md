# Enterprise RAG Assistant

A multi-tenant retrieval-augmented generation (RAG) system. Users sign in, upload documents, and ask questions answered from their own organization's documents only. Everything runs locally: the LLM and embeddings on Ollama, vectors in Qdrant, and users, documents, jobs and audit records in PostgreSQL.

This guide covers two ways of running it, a local development setup and the Docker Compose deployment. It then shows how to use, test, evaluate, release and monitor the system.

---

## Contents

1. [How it works](#1-how-it-works)
2. [Prerequisites](#2-prerequisites)
3. [Installation](#3-installation)
4. [Configuration](#4-configuration)
5. [Start the services (local development)](#5-start-the-services-local-development)
6. [Create the database tables](#6-create-the-database-tables)
7. [Create the first administrator](#7-create-the-first-administrator)
8. [Run the API, worker and UI](#8-run-the-api-worker-and-ui)
9. [Using the web UI](#9-using-the-web-ui)
10. [Using the API directly](#10-using-the-api-directly)
11. [Roles and permissions](#11-roles-and-permissions)
12. [Security model](#12-security-model)
13. [Docker Compose deployment](#13-docker-compose-deployment)
14. [Evaluation, experiments and releases](#14-evaluation-experiments-and-releases)
15. [Running the tests](#15-running-the-tests)
16. [Observability and monitoring](#16-observability-and-monitoring)
17. [CI/CD](#17-cicd)
18. [Troubleshooting](#18-troubleshooting)
19. [Project layout](#19-project-layout)
20. [Known limitations](#20-known-limitations)

---

## 1. How it works

```
 Browser ──► Nginx (:80) ──┬──► Streamlit UI ──► FastAPI ──┬──► PostgreSQL  tenants, users, sessions, documents,
                           │                     ▲  │      │               versions, ingestion jobs, audit, feedback
                           └──► /api/ ───────────┘  │      ├──► Qdrant      chunk vectors (dense + BM25)
                                                    │      └──► Ollama      embeddings + LLM (on the host)
                         ingestion worker ◄── jobs ─┘
                         (claims jobs, embeds, writes Qdrant)
```

In local development you run uvicorn and Streamlit directly, with no Nginx. The Docker deployment is described in [section 13](#13-docker-compose-deployment).

**Uploading a document** (`POST /ingest`, editor or admin):

1. The file is validated: extension, size limit of 20 MB, and the file's actual content signature.
2. The file is stored, and a document record, a new version and an ingestion job are created in PostgreSQL, owned by the uploader's tenant. The API answers **202** with a `job_id`. Identical content that is already indexed returns 200 with no job. An `Idempotency-Key` header makes retries safe.
3. An **ingestion worker** claims the job atomically, with a lease and heartbeats. It first **redacts personal information** (phone numbers, emails, ID and card numbers, profile URLs, and labelled addresses, dates of birth and salaries; see [section 12](#12-security-model)), so it never reaches Qdrant. It then splits the text into 500-character chunks with 100 characters of overlap, embeds each chunk dense (`nomic-embed-text`) and sparse (BM25), and upserts it into the Qdrant collection `enterprise_knowledge_hybrid`. Each chunk is tagged with `tenant_id`, `document_id` and `document_version`.
4. If the worker crashes, its lease expires and another worker picks the job up again, up to 3 attempts. A failed version's points are deleted.

Re-uploading a file with the same name creates a new version. Only the active version is searched.

**Asking a question** (`POST /query`):

1. **Query rewriting** (on by default) turns the question, plus any `conversation_history`, into a standalone search query. The answer is still generated from the original question.
2. **Routing** (off by default) can pick dense, sparse, hybrid, multi-query or metadata-filtered retrieval. Rules handle the clear cases; an LLM handles the rest.
3. **Hybrid search** combines dense and BM25 retrieval with RRF. It always filters to *your tenant* and to *active document versions*, and returns 10 candidates.
4. **Reranking** uses a cross-encoder (`ms-marco-MiniLM-L-6-v2`) to keep the best `top_k` chunks (default 3).
5. **Contextual compression** (on by default) keeps only the sentences most relevant to the question, within a character budget.
6. **PII redaction of the context:** personal information in the chunks is replaced by tags such as `[REDACTED_PHONE]` before the LLM sees them. This also covers documents indexed before ingestion-time redaction existed.
7. **Generation:** `llama3.1:8b` writes the answer from those chunks only, citing `[S1]`, `[S2]` and so on. An answer that cites no supplied source, or a source that doesn't exist, is replaced by the abstention message *"I cannot determine this from the available documents."* A question asking for personal information is answered *"I cannot share personal information."*
8. **PII redaction of the answer:** anything personal the model still produced is redacted before the answer is returned, and the response says so (`pii_redacted: true`).

**Timeouts.** No single slow dependency can hang a request:

- **Per service:** each call has its own limit. Ollama gets 60 seconds, Qdrant 10, and a new PostgreSQL connection 5.
- **Per question:** the whole pipeline for one question runs in a background thread under a 90-second overall limit. When that runs out, the client gets **504 `REQUEST_TIMEOUT`** at once.
- **Outages:** an unreachable Ollama or Qdrant returns **503 `DEPENDENCY_UNAVAILABLE`**.

---

## 2. Prerequisites

| Tool | Version / notes |
|---|---|
| Windows 10/11 | Commands below are for PowerShell. The Git Bash equivalents are similar. |
| Python | **3.14**. Not 3.15: `fastembed` needs `onnxruntime`, which has no Windows build for 3.15 yet. |
| Docker Desktop | Runs PostgreSQL and Qdrant, and the full deployment ([section 13](#13-docker-compose-deployment)). |
| Ollama | Installed on the host (not in Docker), listening on `http://localhost:11434`. |
| ~15 GB disk | For the models, the Docker volumes and the application image (about 4 GB). |

Pull the two Ollama models once:

```powershell
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

---

## 3. Installation

From the project root:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> If PowerShell refuses to run `Activate.ps1`, either run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call `.venv\Scripts\python.exe` directly in every command below.

`requirements.txt` is a Windows `pip freeze`. Linux builds (the Docker image and CI) drop `pywin32` and `python-magic-bin`, add `python-magic` with the system `libmagic1`, and install the CPU build of torch. `Dockerfile.api` shows how.

The first query downloads the cross-encoder model (~90 MB) and the BM25 model from Hugging Face, so it is slower than the rest.

---

## 4. Configuration

Local runtime settings live in `.env` in the project root. The file is git-ignored; never commit it. Start from the template, which lists every variable:

```powershell
Copy-Item .env.example .env
```

The most important settings:

| Variable | Example | Purpose |
|---|---|---|
| `APP_ENV` | `development` | Deployment stage: `development`, `staging` or `production`. Sets `DEBUG` and the default `LOG_LEVEL`. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `GENERATOR_MODEL` / `LLM_MODEL` | `llama3.1:8b` | Answer generation. `GENERATOR_MODEL` wins when both are set; `RAGAS_JUDGE_MODEL` (default: the generator) selects the RAGAS judge; it is recorded in every report. |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Dense embeddings (768 dimensions) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker |
| `QDRANT_URL` | `http://localhost:6333` | Vector store |
| `DATABASE_URL` | `postgresql+psycopg://raguser:raguser@127.0.0.1:5433/ragdb` | PostgreSQL. **Port 5433**, see [Troubleshooting](#18-troubleshooting) |
| `JWT_SECRET_KEY` | *(generated, see below)* | Signs access tokens. Required; the API will not start without it. |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:8501` | Comma-separated browser origins. `*` is rejected at startup. |
| `API_URL` | `http://localhost:8000` | Where the Streamlit UI finds the API. Docker Compose sets `http://api:8000`. |
| `OLLAMA_TIMEOUT_SECONDS`, `QDRANT_TIMEOUT_SECONDS`, `POSTGRES_CONNECT_TIMEOUT_SECONDS`, `QUERY_DEADLINE_SECONDS` | `60`, `10`, `5`, `90` | Timeouts; keep the deadline above the Ollama timeout |
| `QUERY_REWRITE_ENABLED`, `QUERY_ROUTING_ENABLED`, `CONTEXT_COMPRESSION_ENABLED`, `REQUIRE_CITATIONS` | `true`, `false`, `true`, `true` | Retrieval pipeline switches |
| `PII_REDACTION_ENABLED` | `true` | Redact personal information from retrieved chunks (before the LLM) and from answers |
| `PII_REDACT_AT_INGESTION` | `true` | Redact personal information from uploads before they are embedded and stored |
| `RAG_PROMPT_VERSION` | `rag_prompt_v2` | Prompt file under `prompts/`. Releases pin the version in `config/rag_release.json`. |
| `EVALUATION_TENANT_ID` | *(a tenant UUID)* | Tenant whose documents the evaluation searches ([section 14](#14-evaluation-experiments-and-releases)) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | `false`, … | Tracing ([section 16](#16-observability-and-monitoring)). The endpoint must match your account's region. |
| `LANGSMITH_HIDE_CONTENT` | `true` | Hide questions, documents and answers in traces |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | MLflow server for release experiments |
| `METRICS_BEARER_TOKEN` | *(random)* | Required to read `/metrics` from anywhere but this machine |

Generate a strong JWT secret and paste it into `.env`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

**Secrets from files.** For each of `JWT_SECRET_KEY`, `POSTGRES_PASSWORD`, `LANGSMITH_API_KEY` and `METRICS_BEARER_TOKEN`, a `<NAME>_FILE` variable pointing at a file works too. Docker and orchestrator secrets use this. With `POSTGRES_PASSWORD` set, `DATABASE_URL` may leave out the password. See `app/core/secrets.py`.

---

## 5. Start the services (local development)

`deployment/docker-compose.yml` defines the whole stack. For development against a local uvicorn, start just the data services:

```powershell
docker compose -f deployment/docker-compose.yml -f deployment/docker-compose.override.yml up -d postgres qdrant
```

| Service | Container | Address |
|---|---|---|
| Qdrant 1.18.3 | `rag-qdrant` | REST `http://localhost:6333` (dashboard at `/dashboard`), gRPC `6334` |
| PostgreSQL 17 | `rag-postgres` | `127.0.0.1:5433`, database `ragdb`, user `raguser` |

The override file publishes these ports on `127.0.0.1` for development only. Data is kept in the Docker volumes `deployment_qdrant_data` and `deployment_postgres_data`. `down` keeps the data; `down -v` **deletes it**.

The Compose file reads the PostgreSQL password from `deployment/secrets/postgres_password.txt` ([section 13](#13-docker-compose-deployment)). Create the secret files before the first `up`.

Check that every dependency is reachable and consistent (models installed, embedding dimension equal to the Qdrant collection's):

```powershell
python scripts/deployment_preflight.py
```

---

## 6. Create the database tables

Run once, from the project root. It is safe to re-run: existing tables are left alone.

```powershell
python -m app.database.init_all
```

This creates every table, including `ingestion_jobs`. The older per-area scripts (`init_db`, `init_auth`, `init_feedback`, `init_evaluation`) still work, but none of them creates `ingestion_jobs`.

> Scripts that import `app` must be run **as modules** (`python -m ...`) from the project root. `python scripts\x.py` fails with `No module named 'app'`. The preflight script is the exception: it imports nothing from `app`.

---

## 7. Create the first administrator

Each organization is a *tenant*. The first admin, and the tenant itself, are created from the command line:

```powershell
python -m scripts.create_admin
```

You will be asked for the organization name, a short unique slug (e.g. `acme`), the admin email and a password of at least 12 characters (typed hidden). The script prints the new **Tenant ID**.

Further users are best created from the web UI ([section 9](#9-using-the-web-ui)), or with `python -m scripts.create_user`.

---

## 8. Run the API, worker and UI

Use three terminals, all in the project root with the virtual environment active.

```powershell
# Terminal 1: the API
uvicorn app.api.main:app --reload --port 8000

# Terminal 2: the ingestion worker (indexes uploaded documents)
python -m app.workers.ingestion_worker
#   --once processes every runnable job, then exits

# Terminal 3: the web UI
streamlit run app/ui/streamlit_app.py
```

- Health: <http://127.0.0.1:8000/health/live> (process up), <http://127.0.0.1:8000/health/ready> (PostgreSQL, Qdrant and Ollama reachable). `/health` and `/ready` are the older names for the same checks.
- Interactive API docs: <http://127.0.0.1:8000/docs>
- UI: <http://localhost:8501>
- Quality dashboard (feedback analytics): `streamlit run app/ui/quality_dashboard.py --server.port 8502`

Without a running worker, uploads stay `queued`.

---

## 9. Using the web UI

### Sign in

Open the UI and sign in with your email and password. You are signed out automatically when your session ends: 7 days by default, or sooner if an admin disables you or you sign out elsewhere. The UI renews the 15-minute access token in the background. After 5 failed sign-in attempts in one minute, you must wait a minute.

### Upload documents (editor or admin)

1. In the sidebar, under **Document ingestion**, choose one or more files: `.pdf`, `.docx`, `.txt` or `.csv`, up to 20 MB each.
2. Click **Upload and index documents**. The worker indexes them in the background.
3. The file appears under **Knowledge base**. Uploading a file with the same name again creates a new version; only the newest version is searched.

### Ask questions (all roles)

Type a question in the chat box. The answer cites its sources. Open **Retrieved sources** to see each source's file and chunk, its hybrid search score and its rerank score. The **Final context chunks** slider sends between 1 and 10 chunks to the LLM.

Personal information is never shown. Questions asking for it are answered *"I cannot share personal information."*, and any that slips into an answer appears as `[REDACTED_PHONE]`, `[REDACTED_EMAIL]` and so on, with the note *"Personal information was removed from this answer."*

### Delete documents (editor or admin)

Under **Knowledge base**, expand a document, click **Delete document**, then **Confirm deletion**. This removes it from PostgreSQL and all of its chunks from Qdrant.

### Manage users (admin only)

Admins see a **View** switch in the sidebar; choose **User management**.

- **Add user** creates a user in *your* organization.
- **Change role or access:** a role change applies on the user's next request. Disabling a user signs them out everywhere immediately.
- You cannot change your own role or disable yourself.

### Sign out

**Sign out** in the sidebar revokes the session on the server, not just in the browser.

---

## 10. Using the API directly

All endpoints except the health checks require an `Authorization: Bearer <access_token>` header. Behind Nginx, prefix every path with `/api` (e.g. `http://localhost/api/query`).

### Sign in and keep the tokens

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/auth/login `
  -ContentType 'application/json' `
  -Body (@{ email = 'admin@acme.com'; password = Read-Host 'Password' } | ConvertTo-Json)

$headers = @{ Authorization = "Bearer $($login.access_token)" }
```

The response has `access_token` (15 minutes), `refresh_token` (keep it secret, never in a URL or log), `expires_in` and `refresh_expires_in`.

### Endpoint reference

| Method | Path | Who | What it does |
|---|---|---|---|
| GET | `/health`, `/health/live` | anyone | Liveness: the process is up |
| GET | `/ready`, `/health/ready` | anyone | Readiness: PostgreSQL, Qdrant and Ollama are reachable (503 otherwise) |
| GET | `/metrics` | monitoring | Prometheus metrics: bearer `METRICS_BEARER_TOKEN`, or loopback only. Blocked at Nginx. |
| POST | `/auth/login` | anyone | Email and password → access and refresh tokens (5/minute) |
| POST | `/auth/refresh` | refresh token | Body `{"refresh_token": "..."}` → a new token pair; the old one stops working |
| POST | `/auth/logout`, `/auth/logout-all` | signed in | Revoke this session, or all of yours |
| GET | `/auth/me`, `/auth/sessions` | signed in | Your identity; your active sessions |
| POST | `/query` | viewer+ | `{"question": "...", "top_k": 3, "conversation_history": [...]}` → answer, sources, `abstained`, `pii_redacted`. `retrieved_contexts` (the redacted chunk text) is returned to admins only; other roles get `[]`. |
| POST | `/ingest` | editor+ | Multipart upload, field `file`; optional `Idempotency-Key` header. 202 + `job_id` |
| GET | `/ingestion-jobs/{id}` | viewer+ | Job status: `queued`, `processing`, `retrying`, `completed`, `failed` |
| GET | `/documents`, `/documents/{id}` | viewer+ | Your organization's documents |
| DELETE | `/documents/{id}` | editor+ | Delete the document and its chunks |
| GET, POST, PATCH | `/users`, `/users/{id}`, `/users/roles` | admin | User management in your organization |
| GET | `/audit/events` | admin | Your organization's audit log |
| POST | `/feedback` | anyone* | Rate an answer from 1 to 5 |
| GET | `/feedback/analytics` | anyone* | Feedback statistics |

\* Not protected yet; see [Known limitations](#20-known-limitations).

### Examples

```powershell
# Ask a question
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -Headers $headers `
  -ContentType 'application/json' -Body '{"question": "What is our refund policy?", "top_k": 3}'

# Upload a document, then follow its job
$job = curl.exe -s -X POST http://127.0.0.1:8000/ingest `
  -H "Authorization: Bearer $($login.access_token)" -F "file=@data/raw/rag_sample.txt" | ConvertFrom-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ingestion-jobs/$($job.job_id)" -Headers $headers
```

### Common status codes

| Code | Meaning |
|---|---|
| 401 | Missing, invalid, expired or revoked token. Refresh, or sign in again. |
| 403 | Your role lacks the permission |
| 404 | Not found, **or it belongs to another organization**. The two cases are deliberately indistinguishable. |
| 409 | Duplicate, such as an email that is already registered |
| 413 | Upload larger than 20 MB |
| 422 | Request validation failed, or an `Idempotency-Key` reused for a different file |
| 429 | Too many sign-in attempts |
| 500 | Unexpected server error. The response never includes internal details; quote its `X-Request-ID`. |
| 503 | A dependency (Ollama, Qdrant) is unavailable (`DEPENDENCY_UNAVAILABLE`) |
| 504 | The query exceeded `QUERY_DEADLINE_SECONDS` (`REQUEST_TIMEOUT`) |

The 503, 504 and unexpected 500 responses use `{"error": {"code": "...", "message": "..."}}`; other errors return `{"detail": "..."}`.

---

## 11. Roles and permissions

| Permission | viewer | editor | admin |
|---|:-:|:-:|:-:|
| Ask questions (`rag:query`) | ✓ | ✓ | ✓ |
| List and read documents (`document:read`) | ✓ | ✓ | ✓ |
| Upload documents (`document:upload`) | | ✓ | ✓ |
| Delete documents (`document:delete`) | | ✓ | ✓ |
| Manage users, view the audit log (`user:manage`) | | | ✓ |

Roles are defined in `app/security/permissions.py`. New users default to **viewer**.

---

## 12. Security model

- **Tenant isolation.** Your tenant always comes from your access token, never from a request body or an uploaded file. Every document lookup, deletion and listing in PostgreSQL, every ingestion-job read, and every Qdrant search and deletion filters on it. Requests for another tenant's resources return 404 and are audited. A fallback path, such as retrieval with the reranker down, never skips the tenant or active-version filter.
- **Authentication.** Access tokens are short-lived (15 minutes, HS256), bound to a server-side session, and carry a unique `jti`, so logout revokes them immediately. Every request re-checks revocation, session, user and tenant.
- **Refresh tokens** rotate on every use, and only their SHA-256 hash is stored. Reusing a rotated token revokes the whole session family.
- **Passwords** are hashed with Argon2 and must be at least 12 characters.
- **Uploads** are checked for extension, size and real file signature.
- **Personal information** (`app/security/pii.py`) is redacted at three points: uploads before they are embedded and stored (`PII_REDACT_AT_INGESTION`), retrieved chunks before the LLM sees them, and the answer before it is returned (`PII_REDACTION_ENABLED`). It covers emails, phone numbers, card numbers (Luhn-checked), SSN/Aadhaar/PAN, LinkedIn/GitHub/social profile URLs, and values labelled as an address, date of birth or salary/CTC. The prompt (`rag_prompt_v2`) also tells the model to refuse such questions. Raw chunk text is returned by `/query` to admins only. Only counts per entity type are recorded (metric, trace, audit), never the values. Names and unlabelled addresses are not detected (see [Known limitations](#20-known-limitations)).
- **HTTP hardening:** security headers in the API and at Nginx, restricted CORS, and rate-limited sign-in. Behind Nginx the API trusts `X-Forwarded-For` (uvicorn `--proxy-headers`), so rate limits and audit records see the real client. The API port is never published.
- **Audit log.** Sign-ins, failures, refreshes, logouts, uploads, deletions, queries, permission denials, cross-tenant attempts and user changes go to `audit_events`. Passwords, tokens, secrets, question text and document contents are never recorded.
- **Traces and metrics** carry no credentials, question text, document content or raw tenant IDs. LangSmith hides run inputs and outputs by default and labels tenants with an opaque keyed reference. Prometheus labels are low-cardinality only.
- **Secrets** live in `.env` (local, git-ignored) or in secret files (`deployment/secrets/`, git-ignored), never in images, the release manifest or source code.

---

## 13. Docker Compose deployment

`deployment/docker-compose.yml` runs the whole stack. The API and the worker share one image (`Dockerfile.api`) and run different commands.

| Service | Responsibility | Networks |
|---|---|---|
| `nginx` | The only public entry point (port 80): `/` → Streamlit (with WebSocket upgrade), `/api/` → FastAPI | public, backend |
| `frontend` | Streamlit UI (`Dockerfile.frontend`) | backend |
| `api` | FastAPI | backend, data, egress, monitoring |
| `worker` | Ingestion jobs | data, egress, monitoring |
| `postgres` | Metadata and job state (PostgreSQL 17) | data |
| `qdrant` | Vectors (1.18.3) | data |
| `prometheus` | Scrapes the API and the workers, evaluates the alert rules | monitoring |
| Ollama | LLM and embeddings, on the Windows host (`host.docker.internal`) | – |

`backend`, `data` and `monitoring` are internal networks with no outside traffic. Only the API and the worker reach the data services. The worker joins `egress` instead of `backend`, because it needs Ollama on the host but must not be reachable from the frontend.

### Secrets and configuration

Non-secret configuration is per stage: `deployment/env/development.env`, `staging.env` and `production.env`, selected by `APP_ENV`. Secrets are files in `deployment/secrets/` (git-ignored), mounted at `/run/secrets/`:

```powershell
# from the project root
Set-Content -NoNewline deployment/secrets/postgres_password.txt 'raguser'   # the password the data volume was created with
python -c "import secrets; print(secrets.token_urlsafe(64), end='')" > deployment/secrets/jwt_secret_key.txt
python -c "import secrets; print(secrets.token_urlsafe(48), end='')" > deployment/secrets/metrics_bearer_token.txt
```

In staging and production, use a secrets manager instead of local files.

### Run it

```powershell
cd deployment
docker compose config --quiet        # validate
docker compose build
docker compose up -d                 # development: the override file is applied automatically
docker compose ps
docker compose logs -f worker
```

- UI: <http://localhost/>
- API through Nginx: <http://localhost/api/health/ready>
- Prometheus (development only, loopback): <http://127.0.0.1:9090>

The project name stays `deployment`, so the existing volumes `deployment_postgres_data` and `deployment_qdrant_data` are reused. New volumes: `uploaded-documents` (shared by the API and the worker at `/app/data/uploads`), `model-cache` (Hugging Face and fastembed models) and `prometheus-data`.

**Development vs. production.** `docker-compose.override.yml` is for development only. It publishes PostgreSQL (5433), Qdrant (6333/6334) and Prometheus (9090) on `127.0.0.1`. Staging and production use the base file only, with an approved image tag:

```powershell
$env:APP_ENV = "production"; $env:APP_IMAGE_TAG = "<approved tag>"
docker compose -f deployment/docker-compose.yml up -d
```

Production also needs HTTPS at Nginx with a valid certificate and an HTTP→HTTPS redirect. Nginx does not replace the API's JWT validation, RBAC, tenant isolation or upload validation.

| Stage | Purpose |
|---|---|
| Development | Local Compose, synthetic documents, LangSmith development project |
| Staging | Production-like configuration; integration and security tests, RAGAS evaluation, regression checks, backup and restore validation |
| Production | Approved immutable images, secured credentials and networking, monitoring, rollback capability |

A candidate is never promoted just because it starts. It must pass the quality, security and operational checks ([section 14](#14-evaluation-experiments-and-releases)).

### Scaling

```powershell
docker compose up -d --scale api=2 --scale worker=3
```

Nginx re-resolves the `api` service every 10 seconds and balances requests across the replicas. Prometheus discovers every replica through DNS. More workers do not necessarily mean more throughput: Ollama on one GPU, PostgreSQL connections (pool of 10 + 20 per process), Qdrant writes and job leases are the limits. The frontend stays at one replica, because a Streamlit session lives in one process.

### Deployment checks

```powershell
python scripts/deployment_preflight.py          # configuration and dependency reachability

$env:RUN_INTEGRATION_TESTS = "1"; $env:API_BASE_URL = "http://localhost/api"
python -m pytest tests/integration -v           # end-to-end: see section 15
```

Persistence check: ingest a document, confirm the job completes, count its PostgreSQL rows and Qdrant vectors, run `docker compose restart`, and count again. Never use `down -v` for this test.

---

## 14. Evaluation, experiments and releases

### The evaluation tenant and dataset

The evaluation searches a dedicated tenant with **synthetic data only**:

- Documents: `data/evaluation/corpus/`, six documents about a fictional company. `supplier_contacts.txt` deliberately contains fictitious contact details (reserved `555-01xx` numbers, `example.com` emails) to test PII handling.
- Golden dataset: `data/evaluation/golden_dataset.jsonl`, version 2.1. It holds 25 answerable questions, each answered by one sentence of the corpus, and 9 unanswerable ones that test abstention. Three of these ask for personal information (category `personal_information`) and must be refused; one answerable question asks a professional fact about the same person, so redaction must not block it.

Set it up once. It needs `EVALUATION_ADMIN_EMAIL` and `EVALUATION_ADMIN_PASSWORD` in `.env`, plus a running API and PostgreSQL:

```powershell
python -m scripts.setup_evaluation_tenant          # creates tenant "rag-eval" + synthetic admin, prints the ID
# put the printed ID in .env as EVALUATION_TENANT_ID, then:
python -m scripts.setup_evaluation_tenant --ingest data/evaluation/corpus
```

The script uploads through `POST /ingest` and processes the jobs with the worker code.

### Run an evaluation

```powershell
python -m scripts.run_evaluation [--save-baseline] [--limit N] [--dataset PATH]
```

It runs every question through the real pipeline and scores answers with RAGAS 0.4.4 (faithfulness, answer relevancy, context precision and recall). The judge (`RAGAS_JUDGE_MODEL`, default the generator) answers with schema-constrained JSON at temperature 0, and the models are loaded into Ollama before the timed questions start. It then adds citation validity, abstention correctness, median and p95 latency, and the error rate. The report, written to `reports/evaluation/runs/<id>.json`, records a **reproducibility snapshot**:

- git commit and number of uncommitted changes;
- prompt SHA-256 and dataset SHA-256;
- evaluation code hash and RAGAS version;
- Ollama model digests, embedding dimension and reranker revision;
- retrieval configuration.

A run passes only when the dataset is valid, it has at least 20 samples, no sample failed, every metric is present, the quality gate passes, and nothing regressed against the baseline. A failed sample is never treated as missing data. `--save-baseline` saves a passing run as the first baseline (`reports/evaluation/baselines/rag_v1_0.json`).

| Metric | Minimum (illustrative Phase 22 policy) |
|---|---|
| faithfulness | 0.85 |
| answer_relevancy | 0.80 |
| context_precision | 0.80 |
| context_recall | 0.80 |
| citation_validity | 1.00 |
| abstention_correctness | 1.00 |
| p95 latency | ≤ 30 s (`RELEASE_P95_LATENCY_SLO_MS`) |
| error rate | 0 (`RELEASE_MAX_ERROR_RATE`) |

### Compare experiments

Change one variable at a time, for example a prompt (`RAG_PROMPT_VERSION=rag_prompt_v3`, prompts live in `prompts/`) or a retrieval setting. Evaluate on the same dataset, then compare:

```powershell
python -m scripts.compare_experiments reports/evaluation/runs/<baseline>.json reports/evaluation/runs/<candidate>.json
```

The scorecard refuses runs on different datasets and lists which major variables changed, warning when more than one did. For each metric it shows the delta, the regression status under the tolerance (0.05 for the RAGAS metrics, 0 for citation validity and abstention), and a paired bootstrap 95% confidence interval. Differences measured on too few samples, or whose interval contains zero, are reported as inconclusive.

### Validate and promote a release

`config/rag_release.json` declares the release (currently `rag-0.2.0`): names, prompt (`rag_prompt_v2`), embedding dimension, retrieval settings and dataset version (`2.1`). Values written as `RECORD_ACTUAL_...` are filled in from the running system; any other value is a pin that must match.

```powershell
python -m scripts.validate_release [--evaluate [--save-baseline]] [--skip-security-tests]
```

`scripts.run_rag_experiment` does the same. The release is approved only if every check passes:

1. **Absolute quality:** the thresholds and SLOs above, recomputed from the report through the evaluation contract (`app/observability/evaluation_contract.py`).
2. **Regression:** compared with the baseline. The very first release may instead create the baseline.
3. **Integrity:** clean git tree; the prompt, dataset, code, model digests and configuration match between the manifest, the report and the running system; the embedding dimension equals the Qdrant collection's.
4. **Evaluation:** the evaluation itself passed.
5. **Security tests:** `tests/security` ran against real PostgreSQL with no failures and no skips.

Every candidate is logged to MLflow, with parameters, metrics, the manifest and a content-free evaluation summary. The decision is recorded on the run (`release_status`, `promotion_reason`, `release_decision.json`) and in `reports/releases/<release_id>/<evaluation_id>.json`. An approved release also becomes `reports/releases/production.json`. Missing evidence always rejects.

MLflow server, as used here:

```powershell
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
```

---

## 15. Running the tests

```powershell
python -m pytest -q                                       # unit + security tests
python -m pytest tests/security -v                        # security suite only
python -m pytest -v --cov=app --cov-report=term-missing   # with coverage
```

- **Security suite** (`tests/security/`): needs PostgreSQL and is skipped otherwise. It creates two real tenants with admin, editor and viewer users and a document, and sends every request through real authentication, role and tenant checks. Everything it creates is deleted afterwards.
- **Integration suite** (`tests/integration/`): opt-in, against a running deployment. It covers health and readiness, authentication, upload → job → worker → `completed`, PostgreSQL and Qdrant contents, cross-tenant 404 and retrieval isolation, a grounded and cited answer, abstention and feedback. With `METRICS_URL` and `METRICS_BEARER_TOKEN` set, it also checks that the monitoring counters move. It creates and deletes its own tenants.

  ```powershell
  $env:RUN_INTEGRATION_TESTS = "1"; $env:API_BASE_URL = "http://localhost/api"
  python -m pytest tests/integration -v
  ```

- LangSmith tracing is switched off for every test (`tests/conftest.py`).
- `python -m scripts.audit_smoke_test` is an interactive smoke test of the audit log against a running API.
- Load tests: see `load_tests/README.md`.

---

## 16. Observability and monitoring

- **Request IDs:** every response carries an `X-Request-ID` header, and the same ID appears in the JSON logs.
- **LangSmith:** with `LANGSMITH_TRACING=true`, each query is one trace, `enterprise_rag_query`. It has spans for rewriting, routing, retrieval, reranking, compression and generation, and metadata covering environment, app version, models, prompt version, retrieval settings, an opaque tenant reference, per-stage latency and token counts. Inputs and outputs are hidden unless `LANGSMITH_HIDE_CONTENT=false`; use that for synthetic data only.
- **Prometheus metrics** (`/metrics`):
  - HTTP requests and latency per route;
  - per-stage durations (rewrite, routing, retrieval, rerank, compression, generation);
  - fallbacks and errors;
  - ingestion jobs, duration and queue depth;
  - dependency status;
  - LLM tokens (`rag_llm_tokens_total`);
  - PII redactions per stage and entity type (`rag_pii_redactions_total{stage="ingestion|context|answer", entity="PHONE|EMAIL|..."}`), and refusals of personal-information questions (`rag_evidence_guard_actions_total{action="refused_personal_information"}`).

  Tokens are labelled `source="reported"` when Ollama reports them (it does) and `estimated` otherwise. Cost (`rag_llm_estimated_cost_usd_total`) is recorded only for hosted models with `LLM_PRICE_*` set. Local Ollama inference has no per-token price: its cost is hardware, electricity and operations.
- **Alerts** (`deployment/prometheus/alerts.yml`) set the initial SLO targets: availability, HTTP 5xx under 1%, p95 latency under 5 s (non-query routes) and under 30 s for `/query`, ingestion success of at least 99%, queue backlog and dependency outages. Percentage alerts require a minimum request volume. These are proposed starting targets, not measured service levels. Alert routing (Alertmanager), owners and runbooks are still to be added.

The quality loop: evaluation dataset → RAGAS → metrics → MLflow → baseline comparison → regression check → release gate → approved release → production feedback → reviewed cases added to the dataset.

---

## 17. CI/CD

`.github/workflows/rag-quality.yml`:

- **tests** runs on every pull request and push. It installs on Python 3.14 with the Linux requirement adjustments, starts a throwaway PostgreSQL service, runs `init_all`, validates the dataset, then runs the unit and security tests. A JWT secret is generated per run.
- **release-gate** runs on pushes to `main` and manual runs only, on a self-hosted runner labelled `rag-eval` that has Ollama, Qdrant, PostgreSQL, MLflow and the evaluation tenant. It runs the preflight, the evaluation and `validate_release`, then uploads the reports. It never runs for pull requests: the repository is public, and fork code must not run on the self-hosted machine. Configure required reviewers on the `release` environment.

Actions are pinned to commit SHAs.

---

## 18. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `password authentication failed for user "raguser"` | A native Windows PostgreSQL service is answering on port 5432. Use `127.0.0.1:5433` in `DATABASE_URL`. |
| Every request to the local API, worker or tests is seconds slower than expected; `test_concurrent_queries_all_succeed_and_run_in_parallel` or `test_killed_worker_job_is_recovered_and_fenced` fail on timing | `localhost` in `.env` makes Windows try IPv6 `::1` first, while the published Docker ports and Ollama listen on IPv4 only: each new connection waits up to its connect timeout. Use `127.0.0.1` in `DATABASE_URL`, `QDRANT_URL`, `OLLAMA_BASE_URL` and `API_URL`. |
| RAGAS judge errors `InstructorRetryException` (missing fields) | The judge must use schema-constrained decoding (`app/evaluation/ragas_models.py`, `Mode.JSON_SCHEMA`); plain JSON mode lets small models echo the schema. |
| `No module named 'app'` | Run scripts as modules from the project root: `python -m scripts.create_admin`. |
| API fails at startup mentioning `JWT_SECRET_KEY` or CORS | Set the secret ([section 4](#4-configuration)); list explicit origins instead of `*`. |
| Uploads stay `queued` | No ingestion worker is running ([section 8](#8-run-the-api-worker-and-ui)). |
| UI shows "RAG API unavailable" | The API is not reachable at `API_URL`. Locally that should be `http://localhost:8000`; in Compose, `http://api:8000`. |
| "Too many sign-in attempts" | 5 attempts per minute per client. Wait a minute. |
| A query returns 504 `REQUEST_TIMEOUT` | The pipeline took longer than `QUERY_DEADLINE_SECONDS`, usually a slow LLM or Ollama loading the model. Raise the deadline and `OLLAMA_TIMEOUT_SECONDS` together. |
| A query returns 503 | Ollama or Qdrant is down. Check `/health/ready`. |
| Answers say "I cannot determine this…" | No relevant document in *your tenant*, or the model gave an uncited answer, which the citation check replaced. |
| Answers say "I cannot share personal information." or show `[REDACTED_…]` | Working as intended: the question asked for personal data. To allow it (synthetic data only), set `PII_REDACTION_ENABLED=false`. |
| A document uploaded before PII redaction still has personal data in Qdrant | Ingestion-time redaction applies to new uploads only. Delete and re-upload the document. Answers are protected either way, because chunks are redacted again at query time. |
| A business number was redacted as `[REDACTED_PHONE]` | A 10–15-digit number grouped like a phone number. Rewrite it in the document (e.g. without separators) or adjust `_is_phone` in `app/security/pii.py`. |
| Containers cannot reach Ollama | Ollama must listen on the host; containers use `http://host.docker.internal:11434`. |
| `docker compose up` fails on a secret | Create the files in `deployment/secrets/` ([section 13](#13-docker-compose-deployment)). |
| Release rejected for "uncommitted changes" | Commit first, then evaluate and validate. The report must come from the committed code. |
| `pip install` fails on `onnxruntime` | You are on Python 3.15. Recreate `.venv` with Python 3.14. |
| LangSmith returns 403 | `LANGSMITH_ENDPOINT` doesn't match your account's region. |
| Warning "Qdrant client version ... incompatible with server version" | Harmless for now; the client is pinned for `ragas`. |

---

## 19. Project layout

```
app/
  api/            FastAPI app (main.py), routers (auth, users, audit), exception handlers, schemas
  core/           Settings (config.py), secrets from files, deadline, exceptions, dependency status
  database/       SQLAlchemy models, connection, ingestion service, job repository, init_all
  retrieval/      Hybrid retrieval with tenant/version filters, rewriting, routing, dispatcher,
                  multi-query, compression, evidence guard, orchestrator
  workers/        Ingestion worker: atomic claiming, leases, heartbeats, recovery
  security/       JWT, passwords, sessions/refresh tokens, RBAC, audit, upload validation, rate limit,
                  PII redaction (pii.py)
  evaluation/     Dataset loader/validator, runner, RAGAS, regression detector, quality gate, orchestrator
  observability/  Logging, metrics, LangSmith config, MLflow tracking, prompt hashing,
                  evaluation contract, release gate, experiment comparison, LLM usage
  release/        Release manifest, approval policy, release pipeline
  ui/             Streamlit apps: main assistant, quality dashboard
  ingestion.py    Loading, chunking, embedding and Qdrant upsert
  reranking.py    Cross-encoder reranking
  generation.py   RAG service: retrieval orchestration, prompting, generation, tracing
config/           rag_release.json (declared release manifest)
prompts/          Versioned prompt files (rag_prompt_v2.txt is in use; v1 is kept for comparison)
scripts/          Setup, evaluation, release, comparison, preflight and smoke-test scripts
deployment/       docker-compose.yml, override, nginx/, prometheus/, env/<stage>.env, secrets/ (git-ignored)
data/evaluation/  Golden dataset and its synthetic corpus
tests/            Unit tests; security/ (real PostgreSQL); integration/ (opt-in, running deployment)
load_tests/       Locust load tests
reports/          Evaluation runs (git-ignored), baselines and release records
```

---

## 20. Known limitations

- `/feedback` and `/feedback/analytics` do not require sign-in yet, and are not tenant-scoped.
- Roles are fixed in code (admin, editor, viewer).
- New organizations (tenants) can only be created from the command line.
- No Alembic migrations: `create_all` only creates missing tables; new columns need a manual `ALTER TABLE`.
- Failed sign-ins for unknown emails have no tenant, so tenant admins cannot see them in `/audit/events`.
- Refresh tokens are sent in the request body. A browser front end other than Streamlit should move them to an HttpOnly cookie with CSRF protection.
- When `/query` times out, its thread finishes, or hits its per-service timeout, in the background.
- Behind Nginx, the Streamlit server calls the API itself. Sign-ins through the UI therefore share the frontend container's address for rate limiting.
- The FastAPI docs page (`/docs`) does not work through the `/api/` prefix; use it directly on the API in development.
- The evaluation judge defaults to the same 8B model as the generator, so RAGAS scores are noisy. Small differences are not meaningful; the comparison script reports confidence intervals for this reason.
- PII redaction is pattern-based. It does not detect personal names or addresses without an `Address:` label, and unusual number formats may be missed or, rarely, over-redacted. An NER model such as Microsoft Presidio would be needed for names.
- `app/hybrid_retrieval.py` and `scripts/ingest_hybrid.py` are older code paths without the tenant filter. Do not use them.
