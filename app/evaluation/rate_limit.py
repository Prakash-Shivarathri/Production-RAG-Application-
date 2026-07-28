"""Shared rate limiter instance for every Gemini call made during an
evaluation run: our own pipeline (retrieval + answer generation), DeepEval's
judge calls, and RAGAS's judge calls all funnel through this one instance —
see app.evaluation.runner, app.evaluation.judge_llm.GeminiDeepEvalModel, and
app.evaluation.judge_llm.build_ragas_llm_and_embeddings.

This has to be one shared budget, not one per component: Gemini's
generate_content quota is tracked per project per model, so separate
rate-limiter objects that are each individually "correct" can still let
combined throughput exceed the real quota and trigger 429s (confirmed while
building this — see judge_llm.py for the specifics).
"""

from app.config.settings import settings
from app.utils.rate_limiter import RateLimiter

eval_rate_limiter = RateLimiter(max_calls=settings.eval_requests_per_minute)
