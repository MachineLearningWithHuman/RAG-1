
import re


CITATION_PATTERN = re.compile(r"\[S(\d+)\]")


def validate_citations(
    answer: str,
    sources: list[dict],
) -> dict:
    """
    Check whether citation references in an answer
    correspond to source IDs supplied to the generator.
    """

    cited_ids = {
        int(match)
        for match in CITATION_PATTERN.findall(answer)
    }

    valid_ids = {
        int(source["id"])
        for source in sources
        if str(source.get("id", "")).isdigit()
    }

    invalid_ids = cited_ids - valid_ids

    return {
        "citation_count": len(cited_ids),
        "valid_citation_count": len(cited_ids & valid_ids),
        "invalid_citation_ids": sorted(invalid_ids),
        "citation_valid": len(invalid_ids) == 0,
        "has_citations": len(cited_ids) > 0,
    }
