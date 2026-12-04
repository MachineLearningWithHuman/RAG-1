import pytest

from app.security.file_validation import validate_upload


def test_rejects_unsupported_extension():
    with pytest.raises(ValueError):
        validate_upload(
            "malicious.exe",
            b"test content",
        )


def test_rejects_empty_file():
    with pytest.raises(ValueError):
        validate_upload(
            "empty.txt",
            b"",
        )


def test_rejects_oversized_file():
    with pytest.raises(ValueError):
        validate_upload(
            "large.txt",
            b"x" * (20 * 1024 * 1024 + 1),
        )


def test_accepts_valid_text_file():
    assert validate_upload(
        "sample.txt",
        b"Valid document content",
    )
