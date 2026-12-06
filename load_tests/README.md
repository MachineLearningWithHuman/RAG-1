# Load testing and reliability targets

## 1. One-time setup: synthetic tenant and account

Load tests use their own tenant (`loadtest`) and a viewer account, never a real user. The setup script also indexes a fictional document (`data/synthetic_supply_chain.txt`), so every query goes through retrieval, reranking and generation.

```powershell
$env:LOADTEST_PASSWORD = "<choose a strong password, 12+ characters>"
# optional: $env:LOADTEST_EMAIL = "loadtest@example.com"
.venv\Scripts\python.exe -m load_tests.setup_load_tenant
```

The script is idempotent. It refuses to run if `LOADTEST_EMAIL` belongs to a user in another tenant.

## 2. Start the stack

Start each in its own terminal:

```powershell
# data services only: the full Compose stack also starts a containerized
# API and worker, which would compete with the processes measured here
docker compose -f deployment/docker-compose.yml -f deployment/docker-compose.override.yml up -d postgres qdrant
.venv\Scripts\python.exe -m uvicorn app.api.main:app --port 8000     # no --reload while measuring
.venv\Scripts\python.exe -m app.workers.ingestion_worker --metrics-port 9101
```

## 3. Run Locust

```powershell
$env:LOADTEST_PASSWORD = "<same password>"
.venv\Scripts\locust.exe -f load_tests/locustfile.py --host http://127.0.0.1:8000
```

Then open http://localhost:8089.

The workload sends `/query`, `/health` and `/ready` in a 5:2:1 ratio. Each Locust process logs in once and shares the token. That's because `/auth/login` allows 5 requests per minute per IP. The token is refreshed automatically when it expires.

### Scenarios

| Scenario      | Users | Spawn rate | Duration | Headless command |
|---------------|------:|-----------:|---------:|------------------|
| Smoke test    | 1     | 1/sec      | 2 min    | `locust -f load_tests/locustfile.py --host http://127.0.0.1:8000 --headless -u 1 -r 1 -t 2m --csv results/smoke` |
| Baseline      | 5     | 1/sec      | 5 min    | `... --headless -u 5 -r 1 -t 5m --csv results/baseline` |
| Moderate load | 10    | 2/sec      | 10 min   | `... --headless -u 10 -r 2 -t 10m --csv results/moderate` |
| Stress test   | 20    | 2/sec      | 10 min   | `... --headless -u 20 -r 2 -t 10m --csv results/stress` |

`--csv` writes `*_stats.csv`, `*_stats_history.csv` and `*_failures.csv`. Add `--html results/<name>.html` for a report.

### What to record alongside Locust

| What | How |
|------|-----|
| GPU utilization and memory (RTX 3050) | `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv -l 5 > results/gpu_<scenario>.csv` |
| Ollama model latency | `rag_generation_duration_seconds` on `/metrics` |
| Retrieval and rerank latency | `rag_retrieval_duration_seconds`, `rag_rerank_duration_seconds` |
| Reranker fallbacks | `rag_rerank_fallbacks_total` |
| API errors by route | `rag_http_requests_total{status=~"5.."}` |
| Queue and dependencies | `rag_ingestion_queue_depth`, `rag_dependency_up` |

`/metrics` is readable from this machine without a token. Take a snapshot before and after each run:

```powershell
curl.exe -s http://127.0.0.1:8000/metrics > results/metrics_<scenario>_after.txt
```

**What to expect:** Ollama on one consumer GPU generates one answer at a time, so `/query` latency grows roughly linearly with concurrent users. Past the point where queued generation exceeds `QUERY_DEADLINE_SECONDS` (90 s), `/query` returns **504 REQUEST_TIMEOUT**. Those 504s are the deadline protecting the API, not a crash. `/health` and `/ready` should stay fast throughout; if they slow down, the event loop is being blocked.

## 4. Reliability targets

These are initial targets to evaluate, not measured results.

| Metric | Initial target | How to measure |
|--------|----------------|----------------|
| API availability | 99.5% | `1 - sum(rate(rag_http_requests_total{status=~"5.."}[5m])) / sum(rate(rag_http_requests_total[5m]))`. Locust's failure % is a client-side check. |
| Non-generation API p95 latency | < 3 s | `histogram_quantile(0.95, sum by (le, endpoint) (rate(rag_http_request_duration_seconds_bucket{endpoint!="/query"}[5m])))` |
| Retrieval p95 latency | < 1 s | `histogram_quantile(0.95, sum by (le) (rate(rag_retrieval_duration_seconds_bucket[5m])))` |
| Ingestion success rate | > 99% | `sum(increase(rag_ingestion_jobs_total{status="completed"}[1h])) / sum(increase(rag_ingestion_jobs_total{status=~"completed\|failed"}[1h]))` (worker `/metrics`) |
| Duplicate job creation | 0 | Enforced by the unique index on `(tenant_id, user_id, idempotency_key)`. Check: `SELECT tenant_id, user_id, idempotency_key, count(*) FROM ingestion_jobs WHERE idempotency_key IS NOT NULL GROUP BY 1,2,3 HAVING count(*) > 1;` |
| Cross-tenant data leakage | 0 | `python -m pytest tests/security -v` (real tenants, no mocked filters) |
| Unhandled API exceptions | 0 in the test suite | `python -m pytest -v`. A 500 `INTERNAL_SERVER_ERROR` in any test is a defect. |

## 5. Failure injection (automated)

`python -m pytest tests/reliability -v` covers the 10.6 scenarios without stopping your services. Real clients are pointed at a closed port instead.

| Failure | Expected | Test |
|---------|----------|------|
| Ollama down | `/query` → 503 `DEPENDENCY_UNAVAILABLE` | `test_dependency_failures.py` |
| Qdrant down | retrieval → 503, nothing leaked | `test_dependency_failures.py` |
| PostgreSQL down | authenticated calls → 503 | `test_dependency_failures.py` |
| Reranker disabled | hybrid-ranking fallback answers | `test_dependency_failures.py` |
| Worker interrupted | a real worker process is killed; lease expires, job recovered, stale completion refused | `test_worker_recovery.py` |
| Invalid document | job `failed`, active version untouched | `test_ingestion_reliability.py` |
| Repeated upload | same `Idempotency-Key` → same job (also under 5 concurrent retries) | `test_ingestion_reliability.py` |

To confirm the same behaviour on the live stack, stop one service while Locust runs (`docker stop rag-qdrant`, or quit Ollama). Watch `/ready` turn 503 and `/query` return 503 instead of 500. Then start the service again and check that both recover without restarting the API.
