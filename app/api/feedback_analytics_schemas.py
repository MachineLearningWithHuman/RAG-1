
from datetime import datetime

from pydantic import BaseModel


class CategoryCount(BaseModel):
    category: str
    count: int


class RecentFeedback(BaseModel):
    id: int
    request_id: str
    question: str
    rating: int
    category: str | None = None
    comment: str | None = None
    created_at: datetime | None = None


class FeedbackAnalyticsResponse(BaseModel):
    total_feedback: int
    average_rating: float
    positive_feedback: int
    negative_feedback: int
    positive_rate: float
    negative_rate: float
    categories: list[CategoryCount]
    recent_feedback: list[RecentFeedback]
