"""Prometheus instrumentation: labels, stage timers, worker outcomes, /metrics access."""

import dataclasses
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY, Histogram

from app.observability.metrics import RAG_ERRORS
from app.observability.middleware import MetricsMiddleware
from app.observability.queue_metrics import update_queue_depth
from app.observability.timing import measure_time


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


# Middleware -------------------------------------------------------------

@pytest.fixture
def instrumented_app():
    app = FastAPI()
    app.add_middleware(MetricsMiddleware)

    @app.get("/items/{item_id}")
    def read_item(item_id: str):
        return {"id": item_id}

    @app.get("/boom")
    def failing_endpoint():
        raise RuntimeError("internal")

    return TestClient(app, raise_server_exceptions=False)


def test_requests_are_labelled_by_route_template(instrumented_app):
    labels = dict(method="GET", endpoint="/items/{item_id}", status="200")
    before = sample("rag_http_requests_total", **labels)

    instrumented_app.get("/items/a1")
    instrumented_app.get("/items/b2")  # different ID, same series

    assert sample("rag_http_requests_total", **labels) == before + 2
    assert sample("rag_http_requests_total", method="GET", endpoint="/items/a1", status="200") == 0
    assert sample("rag_http_request_duration_seconds_count", endpoint="/items/{item_id}") >= 2


def test_unhandled_exception_is_counted_as_500(instrumented_app):
    labels = dict(method="GET", endpoint="/boom", status="500")
    before = sample("rag_http_requests_total", **labels)

    assert instrumented_app.get("/boom").status_code == 500
    assert sample("rag_http_requests_total", **labels) == before + 1


def test_unknown_paths_share_one_label(instrumented_app):
    labels = dict(method="GET", endpoint="unmatched", status="404")
    before = sample("rag_http_requests_total", **labels)

    instrumented_app.get("/no/such/path/123")

    assert sample("rag_http_requests_total", **labels) == before + 1


# Pipeline stage timer ---------------------------------------------------

def test_measure_time_feeds_histogram_and_error_counter():
    histogram = Histogram("rag_test_stage_seconds", "test stage")
    errors_before = sample("rag_pipeline_errors_total", stage="test_stage")

    with measure_time("ok_stage", histogram, "test_stage"):
        pass
    with pytest.raises(ValueError), measure_time("bad_stage", histogram, "test_stage"):
        raise ValueError("boom")

    assert sample("rag_test_stage_seconds_count") == 2
    assert sample("rag_pipeline_errors_total", stage="test_stage") == errors_before + 1
    REGISTRY.unregister(histogram)
    RAG_ERRORS.remove("test_stage")


# Worker -----------------------------------------------------------------

@pytest.mark.parametrize("outcome", ["completed", "failed", "retrying", "lost"])
def test_worker_counts_each_outcome_and_times_it(monkeypatch, outcome):
    from app.workers import ingestion_worker

    monkeypatch.setattr(ingestion_worker, "_run_job", lambda job: outcome)
    count_before = sample("rag_ingestion_jobs_total", status=outcome)
    timed_before = sample("rag_ingestion_job_duration_seconds_count")

    assert ingestion_worker.process_job(MagicMock()) == outcome

    assert sample("rag_ingestion_jobs_total", status=outcome) == count_before + 1
    assert sample("rag_ingestion_job_duration_seconds_count") == timed_before + 1


def test_worker_crash_is_counted_as_error(monkeypatch):
    from app.workers import ingestion_worker

    def crash(job):
        raise ConnectionError("database gone")

    monkeypatch.setattr(ingestion_worker, "_run_job", crash)
    before = sample("rag_ingestion_jobs_total", status="error")

    with pytest.raises(ConnectionError):
        ingestion_worker.process_job(MagicMock())

    assert sample("rag_ingestion_jobs_total", status="error") == before + 1


# Queue depth ------------------------------------------------------------

def test_queue_depth_sets_every_state_including_zero():
    db = MagicMock()
    db.query.return_value.filter.return_value.group_by.return_value.all.return_value = [
        ("queued", 4),
        ("processing", 1),
    ]

    counts = update_queue_depth(db)

    assert counts == {"queued": 4, "retrying": 0, "processing": 1}
    assert sample("rag_ingestion_queue_depth", status="queued") == 4
    assert sample("rag_ingestion_queue_depth", status="retrying") == 0


# /metrics access --------------------------------------------------------

@pytest.fixture
def api(monkeypatch):
    from app.api import main

    # No live probes or database counts: access control is under test.
    monkeypatch.setattr(main, "_refresh_scrape_gauges", lambda: None)
    return main, TestClient(main.app)


def test_metrics_refused_for_non_loopback_without_token(api):
    main, client = api  # TestClient's peer is "testclient", not loopback

    response = client.get("/metrics")

    assert response.status_code == 403
    assert "rag_" not in response.text


def test_metrics_require_the_configured_token(api, monkeypatch):
    main, client = api
    monkeypatch.setattr(
        main, "settings",
        dataclasses.replace(main.settings, METRICS_BEARER_TOKEN="scrape-secret"),
    )

    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 403

    response = client.get("/metrics", headers={"Authorization": "Bearer scrape-secret"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "rag_http_requests_total" in response.text


def test_metrics_allowed_from_loopback_without_token(api):
    main, _ = api
    request = MagicMock()
    request.client.host = "127.0.0.1"
    request.headers = {}

    assert main._metrics_access_allowed(request)

    request.client.host = "10.0.0.5"
    assert not main._metrics_access_allowed(request)
