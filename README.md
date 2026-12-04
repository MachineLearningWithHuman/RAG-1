# Enterprise RAG Assistant

A multi-tenant retrieval-augmented generation (RAG) system. Users sign in, upload documents, and ask questions answered from their own organization's documents only. Everything runs locally: the LLM and embeddings on Ollama, vectors in Qdrant, and users, documents and audit records in PostgreSQL.

This guide takes you from an empty machine to a working system, then shows how to use, test and evaluate it.

---

## Contents

1. [How it works](#1-how-it-works)
2. [Prerequisites](#2-prerequisites)
3. [Installation](#3-installation)
4. [Configuration](#4-configuration)
5. [Start the services](#5-start-the-services)
6. [Create the database tables](#6-create-the-database-tables)
7. [Create the first administrator](#7-create-the-first-administrator)
8. [Run the API and the UI](#8-run-the-api-and-the-ui)
9. [Using the web UI](#9-using-the-web-ui)
10. [Using the API directly](#10-using-the-api-directly)
11. [Roles and permissions](#11-roles-and-permissions)
12. [Security model](#12-security-model)
13. [Evaluation and the quality gate](#13-evaluation-and-the-quality-gate)
14. [Running the tests](#14-running-the-tests)
15. [Observability](#15-observability)
16. [Troubleshooting](#16-troubleshooting)
17. [Project layout](#17-project-layout)
18. [Known limitations](#18-known-limitations)

---

## 1. How it works

```
 Browser ──► Streamlit UI (:8501) ──► FastAPI (:8000) ──┬──► PostgreSQL (:5433)  users, tenants, sessions,
                                          │             │                        documents, versions, audit
                                          │             ├──► Qdrant (:6333)      chunk vectors (dense + BM25)
                                          │             └──► Ollama (:11434)     embeddings + LLM
                                          └── JWT auth, RBAC, tenant filter on every query
```

**Uploading a document** (`POST /ingest`):

1. The file is validated: extension, size limit of 20 MB, and the file's actual content signature.
2. A document record and a new version are created in PostgreSQL, owned by the uploader's organization (tenant).
3. The text is split into 500-character chunks with 100 characters of overlap. Each chunk is embedded twice: dense with `nomic-embed-text`, sparse with BM25.
4. The chunks are stored in the Qdrant collection `enterprise_knowledge_hybrid`, tagged with `tenant_id`, `document_id` and `document_version`.

Re-uploading a file with the same name creates a new version. Only the active version is searched.

**Asking a question** (`POST /query`):

1. **Hybrid search** combines dense and BM25 retrieval. It always filters to *your tenant* and to *active document versions*, and returns 10 candidates.
2. **Reranking** uses a cross-encoder (`ms-marco-MiniLM-L-6-v2`) to keep the best `top_k` chunks (default 3).
3. **Generation:** `llama3.1:8b` writes the answer from those chunks only, with citations.

**Timeouts.** No single slow dependency can hang a request:

- **Per service:** each call has its own limit. Ollama gets 60 seconds, Qdrant 10, and a new PostgreSQL connection 5.
- **Per question:** the whole pipeline for one question runs in a background worker thread under a 90-second overall limit. When that runs out, the client gets **504 `REQUEST_TIMEOUT`** at once. The worker thread itself stops at the next per-service timeout.

All four values are configurable ([section 4](#4-configuration)).

---

## 2. Prerequisites

| Tool | Version / notes |
|---|---|
| Windows 10/11 | Commands below are for PowerShell. The Git Bash equivalents are similar. |
| Python | **3.14**. Not 3.15: `fastembed` needs `onnxruntime`, which has no Windows build for 3.15 yet. |
| Docker Desktop | Runs Qdrant and PostgreSQL. |
| Ollama | Installed on the host (not in Docker), listening on `http://localhost:11434`. |
| ~10 GB disk | For the models and the Docker volumes. |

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

The first query downloads the cross-encoder model (~90 MB) and the BM25 model from Hugging Face, so it is slower than the rest.

---

## 4. Configuration

All runtime settings live in `.env` in the project root. The file is git-ignored; never commit it. Start from the template:

```powershell
Copy-Item .env.example .env
```

Then fill it in:

| Variable | Example | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LLM_MODEL` | `llama3.1:8b` | Answer generation |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Dense embeddings (768 dimensions) |
| `QDRANT_URL` | `http://localhost:6333` | Vector store |
| `QDRANT_COLLECTION` | `enterprise_knowledge` | Legacy dense-only collection (the API uses `enterprise_knowledge_hybrid`) |
| `DATABASE_URL` | `postgresql+psycopg://raguser:raguser@localhost:5433/ragdb` | PostgreSQL. **Port 5433**, see [Troubleshooting](#16-troubleshooting) |
| `JWT_SECRET_KEY` | *(generated, see below)* | Signs access tokens. Required; the API will not start without it. |
| `JWT_ALGORITHM` | `HS256` | |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `15` | Access-token lifetime |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `7` | Refresh-token (session) lifetime |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:8501` | Comma-separated browser origins. `*` is rejected at startup. |
| `OLLAMA_TIMEOUT_SECONDS` | `60` | Seconds before an LLM call fails instead of hanging |
| `QDRANT_TIMEOUT_SECONDS` | `10` | Seconds before a Qdrant request fails |
| `POSTGRES_CONNECT_TIMEOUT_SECONDS` | `5` | Seconds to wait when opening a PostgreSQL connection |
| `QUERY_DEADLINE_SECONDS` | `90` | Overall time limit for one `/query`; keep it above `OLLAMA_TIMEOUT_SECONDS` |
| `EVALUATION_TENANT_ID` | *(a tenant UUID)* | Tenant whose documents the offline evaluation scripts search |
| `LANGSMITH_TRACING` | `false` | Set `true` to send traces to LangSmith |
| `LANGSMITH_API_KEY` | | LangSmith key (only if tracing is on) |
| `LANGSMITH_PROJECT` | `RAG1` | |
| `LANGSMITH_ENDPOINT` | `https://api.smith.langchain.com` | Must match your LangSmith region, e.g. `https://aws.api.smith.langchain.com` or `https://eu.api.smith.langchain.com` |

The four timeout settings are optional. When one is missing, its default above applies. When one is set, it must be a positive whole number, or the API refuses to start.

Generate a strong JWT secret and paste it into `.env`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(64))"
```

---

## 5. Start the services

```powershell
docker compose -f deployment/docker-compose.yml up -d
```

| Service | Container | Address |
|---|---|---|
| Qdrant | `rag-qdrant` | REST `http://localhost:6333` (dashboard at `/dashboard`), gRPC `6334` |
| PostgreSQL 17 | `rag-postgres` | `localhost:5433`, database `ragdb`, user `raguser` |

Data is kept in the Docker volumes `deployment_qdrant_data` and `deployment_postgres_data`. `docker compose ... down` keeps the data; `down -v` **deletes it**.

Check that Ollama and Qdrant are reachable:

```powershell
python scripts/check_environment.py
```

---

## 6. Create the database tables

Run these once, from the project root. They are safe to re-run: existing tables are left alone.

```powershell
python -m app.database.init_db          # documents, document_versions
python -m app.database.init_auth        # tenants, users, sessions, revoked tokens, audit events
python -m app.database.init_feedback    # user feedback
python -m app.database.init_evaluation  # evaluation history
```

> Scripts that import `app` must be run **as modules** (`python -m ...`) from the project root. `python scripts\x.py` fails with `No module named 'app'`.

---

## 7. Create the first administrator

Each organization is a *tenant*. The first admin, and the tenant itself, are created from the command line:

```powershell
python -m scripts.create_admin
```

You will be asked for:

- **Organization name**, e.g. `Acme Corp`.
- **Organization slug**, a short unique ID, e.g. `acme`.
- **Admin email.**
- **Admin password:** at least 12 characters, typed hidden.

The script prints the new **Tenant ID**. Put it in `.env` as `EVALUATION_TENANT_ID` if you plan to run the evaluations.

Every further user is best created from the web UI ([section 9](#9-using-the-web-ui)). There is also a command-line option for an existing organization:

```powershell
python -m scripts.create_user
```

---

## 8. Run the API and the UI

Use two terminals, both in the project root with the virtual environment active.

**Terminal 1, the API:**

```powershell
uvicorn app.api.main:app --reload --port 8000
```

- Health check: <http://127.0.0.1:8000/health>
- Interactive API docs: <http://127.0.0.1:8000/docs>

**Terminal 2, the web UI:**

```powershell
streamlit run app/ui/streamlit_app.py
```

The UI opens at <http://localhost:8501>.

**Optional, the quality dashboard** (feedback analytics):

```powershell
streamlit run app/ui/quality_dashboard.py --server.port 8502
```

---

## 9. Using the web UI

### Sign in

Open <http://localhost:8501> and sign in with the admin email and password from step 7. You are signed out automatically when your session ends: 7 days by default, or sooner if an admin disables you or you sign out elsewhere. The UI renews the 15-minute access token in the background.

After 5 failed sign-in attempts in one minute, you must wait a minute before trying again.

### Upload documents (editor or admin)

1. In the sidebar, under **Document ingestion**, choose one or more files. Supported formats are `.pdf`, `.docx`, `.txt` and `.csv`, up to 20 MB each.
2. Click **Upload and index documents**. Each file shows its progress and the number of chunks created.
3. The file now appears under **Knowledge base**. Uploading a file with the same name again creates a new version; only the newest version is searched.

### Ask questions (all roles)

Type a question in the chat box at the bottom. The answer cites its sources. Open **Retrieved sources** to see:

- which file and chunk each source came from;
- its hybrid search score;
- its cross-encoder (rerank) score.

Use the **Final context chunks** slider in the sidebar to send between 1 and 10 chunks to the LLM. **Clear conversation** empties the chat.

### Delete documents (editor or admin)

Under **Knowledge base**, expand a document, click **Delete document**, then **Confirm deletion**. This removes the document from PostgreSQL and all of its chunks from Qdrant.

### Manage users (admin only)

Admins see a **View** switch in the sidebar. Choose **User management**.

- **The table** lists everyone in your organization, with role, status and creation date. **What each role can do** lists the permissions of each role.
- **Add user:** enter email, initial password (at least 12 characters, entered twice) and role, then click **Create user**. The user is created in *your* organization. Give them the password through a secure channel.
- **Change role or access:**
  - Pick a user, change their role, or untick **Active** to disable them, then **Save changes**.
  - A role change applies on the user's next request.
  - Disabling a user signs them out everywhere immediately.
  - You cannot change your own role or disable yourself, so an organization can't lose its last admin by accident.

### Sign out

Click **Sign out** in the sidebar. This revokes the session on the server, not just in the browser.

---

## 10. Using the API directly

All endpoints except `/health` require an `Authorization: Bearer <access_token>` header. The examples use PowerShell's `Invoke-RestMethod`.

### Sign in and keep the tokens

```powershell
$login = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/auth/login `
  -ContentType 'application/json' `
  -Body (@{ email = 'admin@acme.com'; password = Read-Host 'Password' } | ConvertTo-Json)

$headers = @{ Authorization = "Bearer $($login.access_token)" }
```

The response contains the following fields:

- `access_token`: valid for 15 minutes.
- `refresh_token`: keep it secret, and never put it in a URL or a log.
- `expires_in` and `refresh_expires_in`.

### Endpoint reference

| Method | Path | Who | What it does |
|---|---|---|---|
| GET | `/health` | anyone | Liveness check |
| POST | `/auth/login` | anyone | Email and password → access and refresh tokens (5/minute) |
| POST | `/auth/refresh` | refresh token | Body `{"refresh_token": "..."}` → a new token pair. The old refresh token stops working. |
| POST | `/auth/logout` | signed in | Revoke this session |
| POST | `/auth/logout-all` | signed in | Revoke all of your sessions |
| GET | `/auth/me` | signed in | Your ID, email, tenant and role |
| GET | `/auth/sessions` | signed in | Your active sessions |
| POST | `/query` | viewer+ | `{"question": "...", "top_k": 3}` → answer, sources and contexts |
| POST | `/ingest` | editor+ | Multipart upload with field `file` |
| GET | `/documents` | viewer+ | Your organization's documents |
| GET | `/documents/{id}` | viewer+ | One document |
| DELETE | `/documents/{id}` | editor+ | Delete the document and its chunks |
| GET | `/users` | admin | Users in your organization |
| POST | `/users` | admin | `{"email", "password", "role"}` → create a user (409 if the email exists) |
| PATCH | `/users/{id}` | admin | `{"role": "editor"}` and/or `{"is_active": false}` |
| GET | `/users/roles` | admin | Roles and their permissions |
| GET | `/audit/events` | admin | Your organization's audit log (`limit`, `event_type`, `outcome`) |
| POST | `/feedback` | anyone* | Rate an answer from 1 to 5 |
| GET | `/feedback/analytics` | anyone* | Feedback statistics |

\* These two endpoints are not protected yet; see [Known limitations](#18-known-limitations).

### Examples

```powershell
# Ask a question
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -Headers $headers `
  -ContentType 'application/json' -Body '{"question": "What is our refund policy?", "top_k": 3}'

# Upload a document (curl.exe ships with Windows 10+)
curl.exe -X POST http://127.0.0.1:8000/ingest `
  -H "Authorization: Bearer $($login.access_token)" -F "file=@data/raw/rag_sample.txt"

# List documents
Invoke-RestMethod -Uri http://127.0.0.1:8000/documents -Headers $headers

# Create a user (admin)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/users -Headers $headers `
  -ContentType 'application/json' `
  -Body '{"email": "analyst@acme.com", "password": "a-long-initial-password", "role": "viewer"}'

# Recent failed sign-ins (admin)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/audit/events?event_type=auth.login_failed&limit=20" -Headers $headers
```

### Common status codes

| Code | Meaning |
|---|---|
| 401 | Missing, invalid, expired or revoked token. Refresh, or sign in again. |
| 403 | Your role lacks the permission |
| 404 | Not found, **or it belongs to another organization**. The two cases are deliberately indistinguishable. |
| 409 | Duplicate, such as an email that is already registered |
| 413 | Upload larger than 20 MB |
| 422 | Request validation failed, e.g. password too short or unknown role |
| 429 | Too many sign-in attempts |
| 500 | Unexpected server error. The response never includes internal details; quote its `X-Request-ID` when reporting it. |
| 503 | A dependency is temporarily unavailable (`DEPENDENCY_UNAVAILABLE`). The handler exists, but no endpoint raises this yet; see [Known limitations](#18-known-limitations). |
| 504 | The query exceeded `QUERY_DEADLINE_SECONDS` (`REQUEST_TIMEOUT`) |

Most errors return `{"detail": "..."}`. The 503 and 504 responses, and unexpected 500 errors, use a structured body instead:

```json
{"error": {"code": "REQUEST_TIMEOUT", "message": "The request exceeded its time limit"}}
```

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

- **Tenant isolation.** Your tenant always comes from your access token, never from a request body or an uploaded file.
  - Every document lookup, deletion and listing in PostgreSQL, and every Qdrant search and deletion, filters on it.
  - Requests for another tenant's resources return 404 and are recorded as `security.tenant_access_denied`.
- **Authentication.**
  - Access tokens are short-lived (15 minutes) and signed with HS256.
  - Each one is bound to a server-side session and carries a unique ID (`jti`), so logout revokes it immediately.
  - Every request re-checks that the token is not revoked, the session is active, and both the user and the tenant are active.
- **Refresh tokens.**
  - They are rotated on every use, and only their SHA-256 hash is stored.
  - Reusing an already-rotated refresh token is treated as theft: the whole session family is revoked (`auth.token_reuse_detected`).
- **Passwords** are hashed with Argon2 (`pwdlib`) and must be at least 12 characters.
- **Uploads** are checked for extension, size and real file signature: PDF must start with `%PDF-`, DOCX must be a ZIP, and TXT/CSV must be UTF-8 without NUL bytes.
- **HTTP hardening:**
  - Security headers: `nosniff`, `X-Frame-Options: DENY`, a referrer policy, and `Cache-Control: no-store`.
  - CORS is restricted to `CORS_ALLOWED_ORIGINS` (`*` is refused).
  - Sign-in is rate-limited.
- **Audit log.** Sign-ins, sign-in failures, refreshes, logouts, uploads, deletions, queries, permission denials, cross-tenant attempts and user changes are written to the `audit_events` table.
  - Passwords, tokens, secrets, question text and document contents are never recorded.
- **Secrets** live only in `.env`, which is git-ignored.

---

## 13. Evaluation and the quality gate

The golden dataset is `app/evaluation/golden_dataset.json`. The evaluation scripts search the tenant set in `EVALUATION_TENANT_ID`, so upload the source documents into that tenant first.

```powershell
# Retrieval quality (hit rate / ranking of the expected sources)
python -m app.evaluation.evaluate_retrieval

# Answer quality with RAGAS (faithfulness, answer relevancy, context precision and recall)
python -m app.evaluation.evaluate_ragas
#   → reports in data/processed/ragas_report.json and .csv

# Check metrics against the release thresholds
python -m scripts.run_quality_gate
```

The quality gate reads `evaluation_results/metrics.json`. It exits with 0 if every metric meets its threshold, 1 if any fails, and 2 if the file is missing.

| Metric | Minimum |
|---|---|
| faithfulness | 0.85 |
| answer_relevancy | 0.80 |
| context_precision | 0.80 |
| context_recall | 0.80 |
| citation_validity | 1.00 |
| abstention_correctness | 1.00 |

A GitHub Actions workflow template is in `tests/workflows/rag-quality.yml`. It runs the tests and the gate on pushes and pull requests; to use it, move it to `.github/workflows/`.

---

## 14. Running the tests

```powershell
python -m compileall app tests                                  # syntax check
python -m pytest -v                                             # everything
python -m pytest tests/security -v                              # security suite only
python -m pytest -v --cov=app --cov-report=term-missing         # with coverage
python -m pytest tests/test_deadline.py -v                      # request deadline
```

The async tests need `pytest-asyncio` (`python -m pip install pytest-asyncio`).

`tests/security/test_query_deadline.py` checks that `/query` really answers 504 when the deadline runs out. It goes through the real authentication and audit code; only the slow pipeline is simulated.

The **security suite** (`tests/security/`) needs the PostgreSQL container running and is skipped otherwise.

- **Real data, not mocks.** It creates two real tenants with admin, editor and viewer users and a document in the database. Every request goes through real authentication, role and tenant checks.
- **What it covers:**
  - authentication;
  - role checks;
  - cross-tenant reads, deletes and listings;
  - upload validation;
  - user management: admin-only access, tenant scoping, duplicate emails, and disabling a user.
- **Clean-up:** everything it creates is deleted when the run ends.

There is also an end-to-end smoke test against a running API. It needs an admin and a viewer account, and asks for their passwords:

```powershell
python -m scripts.audit_smoke_test
```

---

## 15. Observability

- **Request IDs:** every response carries an `X-Request-ID` header, and the same ID appears in the server's JSON logs. Quote it when reporting a problem.
- **Timing:** each query logs `hybrid_retrieval`, `cross_encoder_reranking` and `llm_generation` durations (`duration_ms`).
- **LangSmith:** set `LANGSMITH_TRACING=true` plus the key, project and the endpoint for your region to trace every chain run.

---

## 16. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `password authentication failed for user "raguser"` | A native Windows PostgreSQL service is answering on port 5432. This project's container listens on **5433**; make sure `DATABASE_URL` uses `localhost:5433`. |
| `No module named 'app'` | Run scripts as modules from the project root: `python -m scripts.create_admin`, not `python scripts\create_admin.py`. |
| API fails at startup mentioning `JWT_SECRET_KEY` | Generate one ([section 4](#4-configuration)) and put it in `.env`. |
| API fails at startup mentioning CORS | `CORS_ALLOWED_ORIGINS` contains `*`. List explicit origins instead. |
| UI shows "RAG API unavailable" | Uvicorn isn't running on port 8000, or failed to start. Check its terminal. |
| UI sends you back to sign-in | Your session expired, was revoked, or your account was disabled. Sign in again. |
| "Too many sign-in attempts" | Rate limit of 5 attempts per minute per client. Wait a minute. |
| Upload rejected with 400 | Wrong extension, an empty file, or content that doesn't match the extension (e.g. a renamed `.exe`). |
| A query returns 504 `REQUEST_TIMEOUT` | The pipeline took longer than `QUERY_DEADLINE_SECONDS`. This is usually a slow LLM on CPU, or Ollama loading the model the first time. Retry, or raise `QUERY_DEADLINE_SECONDS` and `OLLAMA_TIMEOUT_SECONDS` together, keeping the deadline the larger of the two. |
| Requests fail after about 5 seconds with a database error | PostgreSQL is unreachable, and `POSTGRES_CONNECT_TIMEOUT_SECONDS` expired. Check `docker ps` for `rag-postgres`. |
| Answers say there is no relevant information | No documents are uploaded *in your tenant*, or Ollama isn't running. Check the Knowledge base list and `python scripts/check_environment.py`. |
| `pip install` fails on `onnxruntime` | You are on Python 3.15. Recreate `.venv` with Python 3.14. |
| LangSmith returns 403 | `LANGSMITH_ENDPOINT` doesn't match your account's region. |
| Warning "Qdrant client version ... incompatible with server version" | Harmless for now. The client is pinned to keep `ragas` working; align the versions when upgrading. |
| Need to start completely fresh | `docker compose -f deployment/docker-compose.yml down -v` (**deletes all data**), then repeat steps 5 to 7. |

---

## 17. Project layout

```
app/
  api/            FastAPI app (main.py), routers (auth, users, audit), exception handlers, schemas
  core/           Settings (config.py), request deadline, app exceptions, retry helpers
  database/       SQLAlchemy models, connection, ingestion service, table init scripts
  retrieval/      Tenant- and version-filtered hybrid retrieval, dense retrieval, filters
  security/       JWT, passwords, sessions/refresh tokens, RBAC, audit, upload validation, headers, rate limit
  evaluation/     Golden dataset, RAGAS and retrieval evaluation, metrics, quality gate
  observability/  Request-ID context, timing, JSON logging
  ui/             Streamlit apps: main assistant, quality dashboard
  ingestion.py    Loading, chunking, embedding and Qdrant upsert
  reranking.py    Cross-encoder reranking
  generation.py   Prompting and answer generation
scripts/          check_environment, create_admin, create_user, run_quality_gate, audit_smoke_test
tests/            Unit tests; tests/security/ for end-to-end security tests
deployment/       docker-compose.yml (Qdrant + PostgreSQL)
data/raw/         Sample source documents
data/processed/   Generated artifacts (reports); git-ignored
```

---

## 18. Known limitations

- `/feedback` and `/feedback/analytics` do not require sign-in yet, and are not tenant-scoped.
- Roles are fixed in code (admin, editor, viewer); custom roles are not supported.
- New organizations (tenants) can only be created with `scripts.create_admin`, not from the UI.
- Database schema changes are applied with `create_all`. There are no Alembic migrations, so new columns on existing tables need a manual `ALTER TABLE`.
- Failed sign-ins for unknown emails have no tenant, so tenant admins cannot see them in `/audit/events`. They are still in the `audit_events` table.
- Refresh tokens are sent in the request body. A browser front end other than Streamlit should move them to an HttpOnly cookie with CSRF protection.
- Some resilience helpers are written but not wired in yet, and two of them would fail on import:
  - `app/core/retry.py`, `app/retrieval/resilient_qdrant.py`, `app/database/resilient_repository.py` and `app/core/dependency_health.py` are not used by any endpoint, so 503 responses and automatic retries are not active.
  - `resilient_repository.py` and `dependency_health.py` import `app.database.session`, which does not exist; the engine is in `app.database.connection`.
- When `/query` times out, the worker thread is not killed: it finishes, or hits its per-service timeout, in the background.
- `app/hybrid_retrieval.py` and `scripts/ingest_hybrid.py` are older code paths that do not apply the tenant filter. Do not use them; the API uses `app/retrieval/hybrid_retrieval.py` and `POST /ingest`.
