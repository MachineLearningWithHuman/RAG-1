
from dataclasses import dataclass, field


@dataclass
class EvaluationSample:

    question: str

    ground_truth: str

    reference_contexts: list[str] = field(
        default_factory=list
    )

    expected_answerable: bool = True


@dataclass
class EvaluationResult:

    question: str

    answer: str

    retrieved_contexts: list[str]

    ground_truth: str

    faithfulness: float | None = None

    answer_relevancy: float | None = None

    context_precision: float | None = None

    context_recall: float | None = None

    error: str | None = None
