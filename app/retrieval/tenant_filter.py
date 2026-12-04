from qdrant_client import models


def build_tenant_filter(tenant_id: str):
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.tenant_id",
                match=models.MatchValue(value=tenant_id),
            )
        ]
    )