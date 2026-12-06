"""Deployment preflight: configuration and dependency reachability.

    python scripts/deployment_preflight.py        (or python -m scripts.deployment_preflight)

Reads the environment (and .env when present). Checks:
- required configuration is set (credentials only as present / absent);
- PostgreSQL accepts a connection (bounded timeout);
- Qdrant is healthy and the hybrid collection's dense vector size
  matches the embedding model's dimension;
- Ollama is reachable and both the generator and the embedding model
  are installed.

It does not verify authentication, tenant isolation or end-to-end RAG
correctness: run tests/integration and the release pipeline for that.
Prints no secret values. Exit code 0 when every check passed, else 1.
Needs only requests and psycopg (no application import).
"""

import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import psycopg
import requests

TIMEOUT = 5

REQUIRED = [
    "APP_ENV",
    "DATABASE_URL",
    "QDRANT_URL",
    "OLLAMA_BASE_URL",
    "GENERATOR_MODEL",
    "EMBEDDING_MODEL",
]
# Secrets: either the value or a *_FILE pointing at it.
REQUIRED_SECRETS = ["JWT_SECRET_KEY"]


def load_env_files():
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def secret(name: str) -> str | None:
    value = os.getenv(name)
    path = os.getenv(f"{name}_FILE")
    if not value and path and Path(path).exists():
        value = Path(path).read_text(encoding="utf-8").strip()
    return value or None


def generator_model() -> str | None:
    return os.getenv("GENERATOR_MODEL") or os.getenv("LLM_MODEL")


def check_environment():
    missing = [
        name for name in REQUIRED
        if not (generator_model() if name == "GENERATOR_MODEL" else os.getenv(name))
    ]
    missing += [name for name in REQUIRED_SECRETS if not secret(name)]
    if missing:
        raise RuntimeError(f"Missing configuration: {missing}")
    if "*" in os.getenv("CORS_ALLOWED_ORIGINS", ""):
        raise RuntimeError("CORS_ALLOWED_ORIGINS must not contain '*'")
    return f"APP_ENV={os.getenv('APP_ENV')}"


def check_postgres():
    url = os.environ["DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://", 1)
    password = secret("POSTGRES_PASSWORD")
    kwargs = {"password": password} if password and not urlsplit(url).password else {}
    with psycopg.connect(url, connect_timeout=TIMEOUT, **kwargs) as connection:
        version = connection.execute("SHOW server_version").fetchone()[0]
    return f"PostgreSQL {version}"


def check_qdrant():
    url = os.environ["QDRANT_URL"].rstrip("/")
    requests.get(f"{url}/healthz", timeout=TIMEOUT).raise_for_status()
    collection = os.getenv("QDRANT_HYBRID_COLLECTION", "enterprise_knowledge_hybrid")
    response = requests.get(f"{url}/collections/{collection}", timeout=TIMEOUT)
    if response.status_code == 404:
        return f"healthy; collection {collection} not created yet"
    response.raise_for_status()
    vectors = response.json()["result"]["config"]["params"]["vectors"]
    dense = vectors.get("", next(iter(vectors.values()))) if "size" not in vectors else vectors
    check_qdrant.dimension = dense["size"]
    return f"healthy; {collection} dense size {dense['size']}"


def check_ollama():
    url = os.environ["OLLAMA_BASE_URL"].rstrip("/")
    tags = requests.get(f"{url}/api/tags", timeout=TIMEOUT).json()["models"]
    installed = {model["name"] for model in tags}

    def present(name):
        return name in installed or f"{name}:latest" in installed

    wanted = [generator_model(), os.environ["EMBEDDING_MODEL"]]
    absent = [name for name in wanted if not present(name)]
    if absent:
        raise RuntimeError(f"models not installed in Ollama: {absent}")

    info = requests.post(f"{url}/api/show", json={"model": os.environ["EMBEDDING_MODEL"]},
                         timeout=TIMEOUT).json().get("model_info", {})
    dimension = next((v for k, v in info.items() if k.endswith(".embedding_length")), None)
    collection_dimension = getattr(check_qdrant, "dimension", None)
    if dimension and collection_dimension and dimension != collection_dimension:
        raise RuntimeError(
            f"embedding dimension {dimension} != Qdrant collection size {collection_dimension}: "
            "a new embedding model needs a new collection and re-indexing"
        )
    return f"models present; embedding dimension {dimension}"


CHECKS = [
    ("environment", check_environment),
    ("postgres", check_postgres),
    ("qdrant", check_qdrant),
    ("ollama", check_ollama),
]


def main() -> int:
    load_env_files()
    failed = False
    for name, check in CHECKS:
        try:
            detail = check()
            print(f"PASS  {name:12} {detail}")
        except Exception as exc:  # report every check, never a traceback with secrets
            failed = True
            print(f"FAIL  {name:12} {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
