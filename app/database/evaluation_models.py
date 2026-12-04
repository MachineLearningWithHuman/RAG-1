
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Integer,
    String,
    Float,
    Boolean,
    JSON,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


class RAGEvaluationRun(Base):
    __tablename__ = "rag_evaluation_runs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    dataset_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    model_name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    embedding_model: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    prompt_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    faithfulness: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    answer_relevancy: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    context_precision: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    context_recall: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    citation_validity: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    abstention_correctness: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    quality_gate_passed: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    quality_gate_failures: Mapped[list] = mapped_column(
        JSON,
        nullable=False,
        default=list,
    )

    evaluated_questions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
