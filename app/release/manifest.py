"""Release manifest: what exactly a release candidate consists of.

config/rag_release.json DECLARES a release (names, embedding dimension,
retrieval settings, dataset version). A value written as
"RECORD_ACTUAL_..." is filled in from the running system; any other
value is a pin that must match it.

reproducibility_snapshot() records what is ACTUALLY in use: git commit,
prompt hash, dataset hash, model digests, embedding dimension, retrieval
configuration and evaluation code version. scripts.run_evaluation stores
one in every evaluation report; the release step takes a fresh one and
check_integrity() fails the release when the declared manifest, the
evaluation report and the current system disagree, or when anything
needed to reproduce the run is missing.

Nothing here contains credentials, tenant IDs or document text.
"""

import copy
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RELEASE_CONFIG_PATH = PROJECT_ROOT / "config" / "rag_release.json"
PLACEHOLDER_PREFIX = "RECORD_ACTUAL"

# Code that decides behaviour; changes here make the tree "dirty".
CODE_PATHS = ("app", "scripts", "prompts", "config")
EVALUATION_CODE_DIR = PROJECT_ROOT / "app" / "evaluation"

# Snapshot fields an evaluation report must record and a release must
# reproduce exactly.
SNAPSHOT_FIELDS = (
    "git_commit", "prompt_version", "prompt_sha256", "dataset_sha256",
    "evaluation_code_sha256", "ragas_version", "llm", "llm_digest",
    "embedding", "embedding_digest", "embedding_dimension", "reranker",
    "reranker_revision", "retrieval_config", "top_k",
    "judge", "judge_digest", "judge_config",
)


# Hashes ---------------------------------------------------------------------

def text_sha256(path) -> str:
    """SHA-256 of a text file, line endings normalised to LF."""

    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def evaluation_code_sha256(directory: Path = EVALUATION_CODE_DIR) -> str:
    """One hash over the evaluation code (metric calculation, gates)."""

    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


# System probes (each returns None when the value cannot be determined) ------

def git_state(root: Path = PROJECT_ROOT) -> dict:
    """HEAD commit and the number of uncommitted changes to code paths."""

    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=30,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", *CODE_PATHS)
    dirty = None if status is None else len([line for line in status.splitlines() if line])
    return {"git_commit": commit, "git_dirty_files": dirty}


def _ollama_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def ollama_models(base_url: str, names, timeout: float = 5.0) -> dict:
    """{name: {"digest", "embedding_length"}} from the Ollama server."""

    import httpx

    found = {name: {"digest": None, "embedding_length": None} for name in names}
    try:
        tags = httpx.get(f"{base_url}/api/tags", timeout=timeout).json()["models"]
    except (httpx.HTTPError, KeyError, ValueError):
        return found
    digests = {model["name"]: model.get("digest") for model in tags}
    for name in names:
        found[name]["digest"] = digests.get(_ollama_tag(name))
        try:
            info = httpx.post(
                f"{base_url}/api/show", json={"model": name}, timeout=timeout,
            ).json().get("model_info", {})
        except (httpx.HTTPError, ValueError):
            continue
        found[name]["embedding_length"] = next(
            (value for key, value in info.items() if key.endswith(".embedding_length")),
            None,
        )
    return found


def huggingface_revision(repo_id: str) -> str | None:
    """Commit of the locally cached Hugging Face model snapshot."""

    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo_id, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def qdrant_dense_dimension() -> dict:
    """Collection name and its dense vector size (None if unreachable)."""

    from app.ingestion import COLLECTION_NAME, client

    try:
        vectors = client.get_collection(COLLECTION_NAME).config.params.vectors
    except Exception:
        return {"collection": COLLECTION_NAME, "dimension": None}
    if isinstance(vectors, dict):  # named vectors; the dense one is ""
        vectors = vectors.get("") or next(iter(vectors.values()), None)
    return {"collection": COLLECTION_NAME, "dimension": getattr(vectors, "size", None)}


# Snapshot -------------------------------------------------------------------

def reproducibility_snapshot(*, dataset_path, top_k: int) -> dict:
    """What produces answers and scores right now."""

    from importlib.metadata import version

    from app.core.config import settings
    from app.generation import PROMPT_VERSION, SYSTEM_PROMPT
    from app.observability.prompt_versioning import prompt_sha256
    from app.retrieval.orchestration_config import RetrievalConfig

    from app.evaluation.ragas_models import JUDGE_CONFIG

    models = ollama_models(
        settings.OLLAMA_BASE_URL,
        list(dict.fromkeys([settings.LLM_MODEL, settings.EMBEDDING_MODEL,
                            settings.RAGAS_JUDGE_MODEL])),
    )
    return {
        **git_state(),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_sha256(SYSTEM_PROMPT),
        "dataset_path": str(dataset_path),
        "dataset_sha256": text_sha256(dataset_path),
        "evaluation_code_sha256": evaluation_code_sha256(),
        "ragas_version": version("ragas"),
        "llm": settings.LLM_MODEL,
        "llm_digest": models[settings.LLM_MODEL]["digest"],
        "embedding": settings.EMBEDDING_MODEL,
        "embedding_digest": models[settings.EMBEDDING_MODEL]["digest"],
        "embedding_dimension": models[settings.EMBEDDING_MODEL]["embedding_length"],
        "reranker": settings.RERANKER_MODEL,
        "reranker_revision": huggingface_revision(settings.RERANKER_MODEL),
        "retrieval_config": asdict(RetrievalConfig.from_settings()),
        "top_k": top_k,
        # The judge scores the answers: a different judge (or decoding
        # setup) makes scores incomparable.
        "judge": settings.RAGAS_JUDGE_MODEL,
        "judge_digest": models[settings.RAGAS_JUDGE_MODEL]["digest"],
        "judge_config": dict(JUDGE_CONFIG),
    }


# Manifest -------------------------------------------------------------------

def load_declared_manifest(path=RELEASE_CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _is_placeholder(value) -> bool:
    return isinstance(value, str) and value.startswith(PLACEHOLDER_PREFIX)


def retrieval_method(retrieval_config: dict) -> str:
    """Manifest name of the retrieval method in use."""

    if retrieval_config.get("enable_routing"):
        return "routed"
    strategy = retrieval_config.get("default_strategy", "hybrid")
    # Qdrant hybrid search fuses dense and BM25 results with RRF.
    return "hybrid_rrf" if strategy == "hybrid" else strategy


def resolve_manifest(declared: dict, snapshot: dict, report: dict, qdrant: dict) -> dict:
    """The declared manifest with every actual value recorded."""

    manifest = copy.deepcopy(declared)
    manifest["code"] = {
        "git_commit": snapshot.get("git_commit"),
        "git_dirty_files": snapshot.get("git_dirty_files"),
    }
    manifest["generator"]["digest"] = snapshot.get("llm_digest")
    manifest["embedding"].update(
        digest=snapshot.get("embedding_digest"),
        model_dimension=snapshot.get("embedding_dimension"),
        collection=qdrant.get("collection"),
        collection_dimension=qdrant.get("dimension"),
    )
    manifest["reranker"]["revision"] = snapshot.get("reranker_revision")
    manifest["retrieval"]["config"] = snapshot.get("retrieval_config")
    manifest["prompt"]["sha256"] = snapshot.get("prompt_sha256")
    manifest["evaluation"].update(
        evaluation_id=report.get("evaluation_id"),
        report_dataset_version=report.get("dataset_version"),
        dataset_path=snapshot.get("dataset_path"),
        dataset_sha256=snapshot.get("dataset_sha256"),
        code_sha256=snapshot.get("evaluation_code_sha256"),
        ragas_version=snapshot.get("ragas_version"),
        status=report.get("status"),
    )
    return manifest


def check_integrity(declared: dict, snapshot: dict, report: dict, qdrant: dict) -> list[str]:
    """Every reason the release cannot be identified or reproduced."""

    failures = []

    def require(label, value):
        if value is None or value == "" or _is_placeholder(value):
            failures.append(f"{label}: not recorded")
            return False
        return True

    def pinned(label, declared_value, actual):
        # A placeholder is filled from the system; a real value is a pin.
        if declared_value is not None and not _is_placeholder(declared_value) \
                and actual is not None and declared_value != actual:
            failures.append(f"{label}: manifest pins {declared_value!r}, system has {actual!r}")

    # Code.
    if require("git commit", snapshot.get("git_commit")):
        dirty = snapshot.get("git_dirty_files")
        if dirty is None:
            failures.append("git working tree: state unknown")
        elif dirty:
            failures.append(
                f"git working tree: {dirty} uncommitted change(s) under "
                f"{', '.join(CODE_PATHS)}; the commit does not identify the code"
            )

    # Declared manifest against the running system.
    for label, key in (("release_id", "release_id"),):
        require(label, declared.get(key))
    pinned("generator.name", declared["generator"].get("name"), snapshot.get("llm"))
    require("generator digest", snapshot.get("llm_digest"))
    pinned("generator.digest", declared["generator"].get("digest"), snapshot.get("llm_digest"))
    pinned("embedding.name", declared["embedding"].get("name"), snapshot.get("embedding"))
    require("embedding digest", snapshot.get("embedding_digest"))
    pinned("reranker.name", declared["reranker"].get("name"), snapshot.get("reranker"))
    require("reranker revision", snapshot.get("reranker_revision"))
    pinned("prompt.name", declared["prompt"].get("name"), snapshot.get("prompt_version"))
    require("prompt hash", snapshot.get("prompt_sha256"))
    pinned("prompt.sha256", declared["prompt"].get("sha256"), snapshot.get("prompt_sha256"))
    require("dataset hash", snapshot.get("dataset_sha256"))

    # Embedding compatibility: never mix vectors of different sizes.
    dimensions = {
        "manifest": declared["embedding"].get("dimension"),
        "embedding model": snapshot.get("embedding_dimension"),
        f"Qdrant collection {qdrant.get('collection')}": qdrant.get("dimension"),
    }
    for label, value in dimensions.items():
        require(f"embedding dimension ({label})", value)
    if len({value for value in dimensions.values() if value is not None}) > 1:
        failures.append(f"embedding dimension mismatch: {dimensions}")

    # Retrieval configuration.
    config = snapshot.get("retrieval_config") or {}
    retrieval = declared.get("retrieval", {})
    pinned("retrieval.method", retrieval.get("method"), retrieval_method(config))
    pinned("retrieval.candidate_k", retrieval.get("candidate_k"), config.get("retrieval_k"))
    pinned("retrieval.final_k", retrieval.get("final_k"), snapshot.get("top_k"))

    # The evaluation report must come from this exact system.
    evaluation = declared.get("evaluation", {})
    require("evaluation.dataset_version", evaluation.get("dataset_version"))
    pinned("evaluation.dataset_version", evaluation.get("dataset_version"),
           report.get("dataset_version"))
    recorded = report.get("reproducibility")
    if not recorded:
        failures.append(
            "evaluation report has no reproducibility record; "
            "re-run python -m scripts.run_evaluation"
        )
    else:
        for field in SNAPSHOT_FIELDS:
            if recorded.get(field) != snapshot.get(field):
                failures.append(
                    f"evaluation report {field} differs from the current system "
                    "(re-run the evaluation)"
                )
        if recorded.get("git_dirty_files"):
            failures.append("evaluation ran on uncommitted code")

    return failures
