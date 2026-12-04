import pytest

from app.security.file_validation import (
    MAX_FILE_SIZE,
    FileTooLargeError,
    validate_upload,
)


def test_valid_text_file():
    assert validate_upload("notes.txt", b"hello world")


def test_valid_pdf_signature():
    assert validate_upload("report.pdf", b"%PDF-1.7\n...")


def test_valid_docx_signature():
    assert validate_upload("memo.docx", b"PK\x03\x04rest-of-zip")


def test_extension_is_case_insensitive():
    assert validate_upload("DATA.CSV", b"a,b\n1,2\n")


def test_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported"):
        validate_upload("script.exe", b"MZ...")


def test_empty_file():
    with pytest.raises(ValueError, match="Empty"):
        validate_upload("empty.txt", b"")


def test_file_too_large():
    with pytest.raises(FileTooLargeError):
        validate_upload("big.txt", b"a" * (MAX_FILE_SIZE + 1))


def test_file_at_size_limit_is_allowed():
    assert validate_upload("limit.txt", b"a" * MAX_FILE_SIZE)


def test_pdf_extension_with_wrong_content():
    with pytest.raises(ValueError, match="does not match"):
        validate_upload("fake.pdf", b"just some text")


def test_binary_disguised_as_text():
    with pytest.raises(ValueError, match="does not match"):
        validate_upload("fake.txt", b"MZ\x90\x00\x03\x00")


def test_non_utf8_text_rejected():
    with pytest.raises(ValueError, match="does not match"):
        validate_upload("latin1.csv", b"caf\xe9")
