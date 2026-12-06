"""Versioned prompt files and their content hashes.

Prompts live in prompts/<name>.txt. The SHA-256 of a prompt's contents
identifies the exact prompt in traces, evaluation reports, release
manifests and MLflow runs: a prompt edited without a version bump shows
up as a new hash. Line endings are normalised before hashing, so a
Windows (CRLF) and a Linux (LF) checkout of one prompt hash the same.
"""

import hashlib
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def _read(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not text.strip():
        # An empty file would still hash, and look like a real prompt.
        raise ValueError(f"prompt file is empty: {path}")
    return text


def prompt_path(name: str) -> Path:
    return PROMPT_DIR / f"{name}.txt"


def load_prompt(name: str) -> str:
    """The text of prompts/<name>.txt."""

    return _read(prompt_path(name))


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def prompt_metadata(prompt_path: str) -> dict:
    path = Path(prompt_path)
    content = _read(path).encode("utf-8")

    return {
        "name": path.stem,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }


if __name__ == "__main__":
    print(prompt_metadata(str(prompt_path("rag_prompt_v1"))))
