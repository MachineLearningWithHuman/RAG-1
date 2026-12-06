"""Last checks around generation: only the caller's tenant's chunks
reach the prompt, and an answer that cites no supplied source is
replaced by an abstention.

Retrieval already filters by tenant and active version; the tenant
check here is defence in depth before compression and generation. A
mismatch is an isolation bug upstream, so it is logged as an error
(without content) and the chunk is dropped: fail closed.
"""

import logging
import re

from app.observability.metrics import EVIDENCE_GUARD_ACTIONS

logger = logging.getLogger(__name__)

ABSTENTION = "I cannot determine this from the available documents."

_CITATION = re.compile(r"\[S(\d+)\]")


def drop_foreign_documents(documents: list[dict], tenant_id: str) -> list[dict]:
    """Only chunks whose payload tenant_id is the caller's tenant.

    A chunk without a tenant_id is dropped as well.
    """

    tenant = str(tenant_id)
    kept = [
        doc for doc in documents
        if str(doc.get("metadata", {}).get("tenant_id")) == tenant
    ]

    dropped = len(documents) - len(kept)
    if dropped:
        logger.error(
            "Dropped %d retrieved chunk(s) not belonging to the caller's tenant",
            dropped,
        )
        EVIDENCE_GUARD_ACTIONS.labels(action="dropped_foreign_chunk").inc(dropped)

    return kept


def is_abstention(answer: str) -> bool:
    return "cannot determine this from the available documents" in answer.lower()


def enforce_grounding(answer: str, source_count: int) -> tuple[str, bool]:
    """(answer, abstained).

    The prompt requires a [S#] citation for every claim. An answer with
    no citation, or one citing a source that was never supplied, is not
    grounded in the retrieved evidence, so the abstention is returned
    instead of it.
    """

    if is_abstention(answer):
        return answer, True

    cited = {int(number) for number in _CITATION.findall(answer)}

    if not cited:
        EVIDENCE_GUARD_ACTIONS.labels(action="abstained_uncited").inc()
        return ABSTENTION, True

    if any(number < 1 or number > source_count for number in cited):
        EVIDENCE_GUARD_ACTIONS.labels(action="abstained_invalid_citation").inc()
        return ABSTENTION, True

    return answer, False
