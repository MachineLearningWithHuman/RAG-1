
from sqlalchemy import select, func, case

from app.database.connection import SessionLocal
from app.database.feedback_models import RAGFeedback


def get_feedback_analytics():
    db = SessionLocal()

    try:
        total = db.scalar(
            select(func.count(RAGFeedback.id))
        ) or 0

        average_rating = db.scalar(
            select(func.avg(RAGFeedback.rating))
        ) or 0

        positive = db.scalar(
            select(func.count(RAGFeedback.id)).where(
                RAGFeedback.rating >= 4
            )
        ) or 0

        negative = db.scalar(
            select(func.count(RAGFeedback.id)).where(
                RAGFeedback.rating <= 2
            )
        ) or 0

        categories = db.execute(
            select(
                RAGFeedback.category,
                func.count(RAGFeedback.id),
            )
            .group_by(RAGFeedback.category)
        ).all()

        recent_feedback = db.execute(
            select(
                RAGFeedback.id,
                RAGFeedback.request_id,
                RAGFeedback.question,
                RAGFeedback.rating,
                RAGFeedback.category,
                RAGFeedback.comment,
                RAGFeedback.created_at,
            )
            .order_by(RAGFeedback.created_at.desc())
            .limit(20)
        ).all()

        return {
            "total_feedback": total,
            "average_rating": round(float(average_rating), 2),
            "positive_feedback": positive,
            "negative_feedback": negative,
            "positive_rate": round(
                positive / total * 100, 2
            ) if total else 0,
            "negative_rate": round(
                negative / total * 100, 2
            ) if total else 0,
            "categories": [
                {
                    "category": category or "uncategorized",
                    "count": count,
                }
                for category, count in categories
            ],
            "recent_feedback": [
                {
                    "id": row.id,
                    "request_id": row.request_id,
                    "question": row.question,
                    "rating": row.rating,
                    "category": row.category,
                    "comment": row.comment,
                    "created_at": (
                        row.created_at.isoformat()
                        if row.created_at else None
                    ),
                }
                for row in recent_feedback
            ],
        }

    finally:
        db.close()
