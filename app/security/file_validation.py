from pathlib import Path

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}
MAX_FILE_SIZE = 20 * 1024 * 1024


class FileTooLargeError(ValueError):
    """Upload exceeds MAX_FILE_SIZE (mapped to HTTP 413)."""


def _matches_signature(extension: str, content: bytes) -> bool:
    """Check the file's leading bytes agree with its extension.

    This only confirms the format is plausible; it does not make the
    file safe. Parsing should still happen in an isolated worker.
    """

    if extension == ".pdf":
        return content.startswith(b"%PDF-")

    if extension == ".docx":
        # DOCX is a ZIP container.
        return content.startswith(b"PK\x03\x04")

    if extension in {".txt", ".csv"}:
        # Plain text: must be valid UTF-8 and contain no NUL bytes
        # (rules out disguised binaries).
        if b"\x00" in content:
            return False
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True

    return False


def validate_upload(filename: str, content: bytes):
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file extension")

    if not content:
        raise ValueError("Empty file")

    if len(content) > MAX_FILE_SIZE:
        raise FileTooLargeError("File exceeds 20 MB limit")

    if not _matches_signature(extension, content):
        raise ValueError(
            "File content does not match its extension"
        )

    return True
