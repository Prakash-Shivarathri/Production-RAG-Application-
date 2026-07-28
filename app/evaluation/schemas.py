"""Data structures for evaluation: labeled test cases, per-question results,
and the state of a background evaluation run.
"""

import time
from dataclasses import dataclass, field
from enum import StrEnum


@dataclass
class EvalCase:
    """One labeled row from the Q&A dataset."""

    id: str
    question: str
    question_type: str
    difficulty: str
    expected_answer: str
    primary_document: str


@dataclass
class EvalRowResult:
    """The full evaluation outcome for one `EvalCase`, one CSV row."""

    id: str
    question: str
    question_type: str
    difficulty: str
    primary_document: str
    expected_answer: str
    generated_answer: str
    retrieved_sources: str  # semicolon-joined filenames, for a quick eyeball check
    ragas_faithfulness: float | None
    ragas_context_precision: float | None
    ragas_context_recall: float | None
    ragas_answer_correctness: float | None
    deepeval_hallucination: float | None
    deepeval_relevancy: float | None
    deepeval_bias: float | None
    error: str = ""


CSV_FIELDNAMES = [
    "id",
    "question",
    "question_type",
    "difficulty",
    "primary_document",
    "expected_answer",
    "generated_answer",
    "retrieved_sources",
    "ragas_faithfulness",
    "ragas_context_precision",
    "ragas_context_recall",
    "ragas_answer_correctness",
    "deepeval_hallucination",
    "deepeval_relevancy",
    "deepeval_bias",
    "error",
]


class EvalRunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class EvalRun:
    """Tracks one background evaluation job from start to finish."""

    run_id: str
    status: EvalRunStatus = EvalRunStatus.QUEUED
    total_cases: int = 0
    completed_cases: int = 0
    csv_path: str | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
