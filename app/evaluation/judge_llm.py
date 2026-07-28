"""Builds the Gemini-backed 'judge' models used by RAGAS and DeepEval to score
generated answers. Centralized here so both evaluator modules share one
rate-limiting story and one place to swap judge models later.

Only imported lazily (from app.evaluation.ragas_evaluator /
deepeval_evaluator, themselves only imported from app.evaluation.runner) so
these heavy, optional dependencies are never touched unless an evaluation
run actually starts.
"""

import logging

from deepeval.models.base_model import DeepEvalBaseLLM
from google import genai

from app.config.settings import settings
from app.evaluation.rate_limit import eval_rate_limiter
from app.utils.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


def build_ragas_llm_and_embeddings():
    """Wrap Gemini (via langchain-google-genai) as RAGAS's judge LLM + embeddings.

    Gemini's `generate_content` quota is shared across every caller that hits
    the same model in the same project — our own pipeline calls, DeepEval's
    judge calls, and RAGAS's judge calls all draw from one real quota bucket,
    regardless of how many separate rate-limiter *objects* exist in our code.
    A first version of this gave RAGAS its own independent
    `langchain_core.rate_limiters.InMemoryRateLimiter`, which in testing let
    combined throughput exceed the real per-minute quota and triggered 429s.
    So instead we subclass `ChatGoogleGenerativeAI` to route its async
    generation calls through the exact same `eval_rate_limiter` used
    elsewhere in an evaluation run — one shared budget, not two.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    class _RateLimitedChatGoogleGenerativeAI(ChatGoogleGenerativeAI):
        async def _agenerate(self, *args, **kwargs):
            await eval_rate_limiter.acquire()
            return await super()._agenerate(*args, **kwargs)

    chat = _RateLimitedChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.gemini_api_key,
    )
    # Embeddings use a separate Gemini quota bucket from generate_content (the
    # 429 we hit in testing was specifically on generate_content), and
    # AnswerCorrectness only issues a couple of embedding calls per question,
    # so this is left ungated for now.
    embeddings = GoogleGenerativeAIEmbeddings(
        model=f"models/{settings.embedding_model}",
        google_api_key=settings.gemini_api_key,
    )
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(embeddings)


class GeminiDeepEvalModel(DeepEvalBaseLLM):
    """Adapts Gemini to DeepEval's `DeepEvalBaseLLM` interface.

    `generate`/`a_generate` deliberately don't accept a `schema` kwarg —
    DeepEval's `generate_with_schema`/`a_generate_with_schema` detect the
    resulting TypeError and fall back to plain-text generation, then parse
    JSON out of it themselves. No structured-output plumbing needed here.
    """

    def __init__(self, model_name: str, rate_limiter: RateLimiter) -> None:
        self._rate_limiter = rate_limiter
        self._client = genai.Client(api_key=settings.gemini_api_key)
        super().__init__(model=model_name)

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return self.name

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(model=self.name, contents=prompt)
        return response.text

    async def a_generate(self, prompt: str) -> str:
        await self._rate_limiter.acquire()
        response = await self._client.aio.models.generate_content(
            model=self.name, contents=prompt
        )
        return response.text
