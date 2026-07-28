"""RAGAS-based evaluation: Faithfulness, Context Precision, Context Recall,
Answer Correctness.

Imported lazily by app.evaluation.runner so the `ragas` dependency (only
installed via the `evaluation` extra) isn't required just to import the rest
of the app.
"""

import logging

from app.evaluation import _ragas_compat  # noqa: F401  (must precede `import ragas`)
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import (
    AnswerCorrectness,
    AnswerSimilarity,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.evaluation.judge_llm import build_ragas_llm_and_embeddings

logger = logging.getLogger(__name__)

_llm, _embeddings = build_ragas_llm_and_embeddings()

# AnswerCorrectness computes a semantic-similarity component via a separate
# AnswerSimilarity metric — passing raw `embeddings` alone isn't enough, it
# asserts `self.answer_similarity is not None` internally.
_answer_similarity = AnswerSimilarity(embeddings=_embeddings)

_metrics = {
    "ragas_faithfulness": Faithfulness(llm=_llm),
    "ragas_context_precision": ContextPrecision(llm=_llm),
    "ragas_context_recall": ContextRecall(llm=_llm),
    "ragas_answer_correctness": AnswerCorrectness(
        llm=_llm, embeddings=_embeddings, answer_similarity=_answer_similarity
    ),
}


async def evaluate_ragas(
    question: str, answer: str, contexts: list[str], ground_truth: str
) -> dict[str, float | None]:
    """Score one (question, answer, contexts) triple against `ground_truth`.

    A metric that fails (e.g. a transient API error or malformed judge
    response) scores `None` for that row rather than failing the whole run —
    the other metrics and the remaining dataset still get scored.
    """
    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
        reference=ground_truth,
    )

    results: dict[str, float | None] = {}
    for key, metric in _metrics.items():
        try:
            results[key] = await metric.single_turn_ascore(sample)
        except Exception:
            logger.exception("RAGAS metric '%s' failed for question: %s", key, question)
            results[key] = None
    return results
