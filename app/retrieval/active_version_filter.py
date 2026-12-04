# from qdrant_client.models import (
#     Filter,
#     FieldCondition,
#     MatchValue,
#     FilterSelector,
# )


# def build_active_version_filter(active_versions: list[dict]):
#     conditions = []

#     for item in active_versions:
#         conditions.append(
#             Filter(
#                 must=[
#                     FieldCondition(
#                         key="metadata.document_id",
#                         match=MatchValue(value=str(item["document_id"])),
#                     ),
#                     FieldCondition(
#                         key="metadata.document_version",
#                         match=MatchValue(value=item["version"]),
#                     ),
#                 ]
#             )
#         )

#     if not conditions:
#         return None

#     return Filter(should=conditions)




from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
)


def build_active_version_filter(
    active_versions: list[dict],
) -> Filter | None:
    """
    Build an OR filter across active documents.
    Each document must match both its ID and active version.
    """

    if not active_versions:
        return None

    conditions = []

    for item in active_versions:
        conditions.append(
            Filter(
                must=[
                    FieldCondition(
                        key="metadata.document_id",
                        match=MatchValue(
                            value=str(item["document_id"])
                        ),
                    ),
                    FieldCondition(
                        key="metadata.document_version",
                        match=MatchValue(
                            value=int(item["version"])
                        ),
                    ),
                ]
            )
        )

    return Filter(should=conditions)

def build_tenant_filter(tenant_id: str) -> Filter:
    """Restrict a Qdrant search to one tenant's chunks."""

    return Filter(
        must=[
            FieldCondition(
                key="metadata.tenant_id",
                match=MatchValue(value=str(tenant_id)),
            )
        ]
    )
