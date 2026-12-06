"""Locust workload for the RAG API.

    $env:LOADTEST_PASSWORD = "<the load-test account password>"
    locust -f load_tests/locustfile.py --host http://127.0.0.1:8000

Uses the synthetic account from load_tests/setup_load_tenant.py
(LOADTEST_EMAIL, default loadtest@example.com), never a real user.

Authentication: /auth/login is limited to 5 requests per minute per
IP, so simulated users do not each log in. Each Locust process logs in
ONCE and its users share the access token. On a 401 (the token lasts
15 minutes) exactly one user refreshes it; the refresh token rotates
on every use and reusing an old one revokes the whole session, so
refreshes are serialized.
"""

import itertools
import os
import time

import gevent.lock
import requests
from locust import HttpUser, between, events, task

EMAIL = os.getenv("LOADTEST_EMAIL", "loadtest@example.com")
PASSWORD = os.getenv("LOADTEST_PASSWORD")

# Synthetic questions about load_tests/data/synthetic_supply_chain.txt.
QUESTIONS = itertools.cycle([
    "What forecasting algorithm is used?",
    "How many SKUs and locations are forecast?",
    "Which metrics evaluate forecast quality?",
    "What service level does safety stock target?",
    "How often are purchase orders generated?",
    "What is the purpose of inventory optimization?",
])

# Generation on a local GPU can take a long time; the API's own
# deadline (QUERY_DEADLINE_SECONDS, 90 s) answers 504 before this.
QUERY_TIMEOUT = 120


class SharedSession:
    """One login per Locust process; serialized token refresh."""

    def __init__(self):
        self.lock = gevent.lock.Semaphore()
        self.access_token = None
        self.refresh_token = None
        self.generation = 0  # bumps on every new token
        self.host = None

    def headers(self):
        return {"Authorization": f"Bearer {self.access_token}"}

    def login(self, host):
        if not PASSWORD:
            raise RuntimeError("Set LOADTEST_PASSWORD (see load_tests/setup_load_tenant.py).")
        with self.lock:
            if self.access_token:
                return
            self.host = host
            for _ in range(10):
                response = requests.post(
                    f"{host}/auth/login",
                    json={"email": EMAIL, "password": PASSWORD},
                    timeout=30,
                )
                if response.status_code == 429:  # rate limited: wait and retry
                    time.sleep(int(response.headers.get("Retry-After", 15)))
                    continue
                response.raise_for_status()
                self._store(response.json())
                return
            raise RuntimeError("Could not log in: rate limited")

    def refresh(self, seen_generation):
        """Refresh unless another user already did since we saw the token."""

        with self.lock:
            if self.generation != seen_generation:
                return
            response = requests.post(
                f"{self.host}/auth/refresh",
                json={"refresh_token": self.refresh_token},  # body, never the URL
                timeout=30,
            )
            if response.status_code != 200:
                self.access_token = None  # next user logs in again
                return
            self._store(response.json())

    def logout(self):
        if self.access_token and self.refresh_token:
            requests.post(
                f"{self.host}/auth/logout",
                headers=self.headers(),
                timeout=10,
            )

    def _store(self, body):
        self.access_token = body["access_token"]
        self.refresh_token = body["refresh_token"]
        self.generation += 1


SESSION = SharedSession()


@events.quitting.add_listener
def _logout(environment, **kwargs):
    try:
        SESSION.logout()
    except Exception:
        pass


class RAGUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        SESSION.login(self.host)

    def _authorized_post(self, path, **kwargs):
        generation = SESSION.generation
        response = self.client.post(path, headers=SESSION.headers(), **kwargs)
        if response.status_code == 401:
            SESSION.refresh(generation)
            response = self.client.post(path, headers=SESSION.headers(), **kwargs)
        return response

    @task(5)
    def query_rag(self):
        with self._authorized_post(
            "/query",
            json={"question": next(QUESTIONS), "top_k": 3},
            timeout=QUERY_TIMEOUT,
            name="/query",
            catch_response=True,
        ) as response:
            if response.status_code == 200:
                # Reranker fallbacks still count as successes; watch
                # rag_rerank_fallbacks_total on /metrics for them.
                response.success()
            elif response.status_code in (503, 504):
                code = response.json().get("error", {}).get("code", response.status_code)
                response.failure(f"{response.status_code} {code}")
            else:
                response.failure(f"HTTP {response.status_code}")

    @task(2)
    def check_health(self):
        self.client.get("/health", name="/health")

    @task(1)
    def check_ready(self):
        with self.client.get("/ready", name="/ready", catch_response=True) as response:
            if response.status_code == 503:
                unavailable = response.json()["detail"]["unavailable_dependencies"]
                response.failure(f"not ready: {', '.join(unavailable)}")
