"""Durable storage for uploaded documents.

Layout: <UPLOAD_STORAGE_DIR>/<tenant_id>/<document_id>/v<version>/<filename>

The original filename is kept because ingestion uses it as the chunk
"source" shown in citations. Every path component except the filename
is a UUID or an integer, and the filename is reduced to its final
component, so a client cannot steer the write outside the tenant's
directory.
"""

import os
import shutil
import uuid
from pathlib import Path

from app.core.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def storage_root() -> Path:
    root = Path(settings.UPLOAD_STORAGE_DIR)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root.resolve()


def _safe_filename(filename: str) -> str:
    name = Path(filename or "").name
    if not name or name in {".", ".."} or name != filename.strip():
        raise ValueError("Invalid filename.")
    return name


def document_dir(tenant_id, document_id) -> Path:
    return storage_root() / str(uuid.UUID(str(tenant_id))) / str(
        uuid.UUID(str(document_id))
    )


def save_version_file(
    tenant_id,
    document_id,
    version: int,
    filename: str,
    content: bytes,
) -> Path:
    """Write the upload durably and return its absolute path.

    Written to a temporary name, flushed to disk, then atomically
    renamed, so a reader never sees a partial file.
    """

    target_dir = document_dir(tenant_id, document_id) / f"v{int(version)}"
    target_dir.mkdir(parents=True, exist_ok=True)

    target = target_dir / _safe_filename(filename)
    temp = target.with_name(target.name + ".part")

    with open(temp, "wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temp, target)
    return target


def to_relative(path: Path) -> str:
    """Path as stored in PostgreSQL: relative to the storage root."""
    return Path(path).resolve().relative_to(storage_root()).as_posix()


def from_relative(stored: str) -> Path:
    """Resolve a stored path, refusing anything outside the root."""
    root = storage_root()
    path = (root / stored).resolve()
    if root not in path.parents:
        raise ValueError("Stored path is outside the upload storage.")
    return path


def delete_version_file(path: Path) -> None:
    path = Path(path)
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()  # the v<version> directory, if now empty
    except OSError:
        pass


def delete_document_files(tenant_id, document_id) -> None:
    folder = document_dir(tenant_id, document_id)
    shutil.rmtree(folder, ignore_errors=True)
    try:
        folder.parent.rmdir()  # the tenant directory, if now empty
    except OSError:
        pass
