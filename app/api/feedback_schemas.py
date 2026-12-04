
from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)

    rating: int = Field(ge=1, le=5)

    category: str | None = Field(
        default=None,
        max_length=50,
    )

    comment: str | None = None


class FeedbackResponse(BaseModel):
    status: str
    feedback_id: int
