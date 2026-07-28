"""DeepEval-based evaluation: Hallucination, Answer Relevancy, Bias.

Imported lazily by app.evaluation.runner so the `deepeval` dependency (only
installed via the `evaluation` extra) isn't required just to import the rest
of the app.
"""

import logging

from deepeval.metrics import AnswerRelevancyMetric, BiasMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase

from app.config.settings import settings
from app.evaluation.judge_llm import GeminiDeepEvalModel
from app.evaluation.rate_limit import eval_rate_limiter

logger = logging.getLogger(__name__)

_judge_model = GeminiDeepEvalModel(model_name=settings.llm_model, rate_limiter=eval_rate_limiter)

_metrics = {
    "deepeval_hallucination": HallucinationMetric(model=_judge_model, include_reason=False),
    "deepeval_relevancy": AnswerRelevancyMetric(model=_judge_model, include_reason=False),
    "deepeval_bias": BiasMetric(model=_judge_model, include_reason=False),
}


async def evaluate_deepeval(
    question: str, answer: str, contexts: list[str]
) -> dict[str, float | None]:
    """Score one (question, answer, contexts) triple on all 3 DeepEval metrics.

    A metric that fails scores `None` for that row rather than failing the
    whole run.
    """
    test_case = LLMTestCase(input=question, actual_output=answer, context=contexts)

    results: dict[str, float | None] = {}
    for key, metric in _metrics.items():
        try:
            await metric.a_measure(test_case)
            results[key] = metric.score
        except Exception:
            logger.exception("DeepEval metric '%s' failed for question: %s", key, question)
            results[key] = None
    return results
