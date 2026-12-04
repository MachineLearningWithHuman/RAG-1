
from app.evaluation.citation_validator import validate_citations


def test_valid_citation():
    answer = "LightGBM is used [S1]."
    sources = [{"id": "1"}]

    result = validate_citations(answer, sources)

    assert result["citation_valid"] is True
    assert result["valid_citation_count"] == 1


def test_invalid_citation():
    answer = "LightGBM is used [S3]."
    sources = [{"id": "1"}, {"id": "2"}]

    result = validate_citations(answer, sources)

    assert result["citation_valid"] is False
    assert result["invalid_citation_ids"] == [3]


def test_answer_without_citations():
    answer = "LightGBM is used."
    sources = [{"id": "1"}]

    result = validate_citations(answer, sources)

    assert result["has_citations"] is False
