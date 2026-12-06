from enum import Enum
from pydantic import BaseModel, Field


class RetrievalStrategy(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    MULTI_QUERY = "multi_query"
    METADATA_FILTERED = "metadata_filtered"


class QueryRoute(BaseModel):

    strategy: RetrievalStrategy

    reason: str = Field(
        description="Short explanation for route selection"
    )

    complexity: str = Field(
        description="simple, moderate or complex"
    )

    requires_metadata_filter: bool = False