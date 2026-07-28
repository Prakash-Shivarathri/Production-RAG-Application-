"""Background job that runs the full evaluation pipeline: for each labeled
Q&A case, retrieves context and generates an answer through the live RAG
pipeline, scores it with both RAGAS and DeepEval, and writes results to CSV
incrementally — so an interrupted or partially-failed run still leaves
usable output up to the last completed row.
"""

import csv
import logging
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from app.config.settings import settings
from app.evaluation.datasets import load_qa_dataset
from app.evaluation.jobs import get_run
from app.evaluation.rate_limit import eval_rate_limiter
from app.evaluation.schemas import CSV_FIELDNAMES, EvalCase, EvalRowResult, EvalRunStatus
from app.llm.llm_service import generate_answer_stream
from app.retrieval.retriever import retriever

logger = logging.getLogger(__name__)


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]


async def _generate_answer(question: str, context_texts: list[str]) -> str:
    parts = [token async for token in generate_answer_stream(question, context_texts)]
    return "".join(parts)


async def _evaluate_one(case: EvalCase) -> EvalRowResult:
    # Imported lazily: both modules pull in ragas/deepeval, which are only
    # installed via the optional `evaluation` extra.
    from app.evaluation.deepeval_evaluator import evaluate_deepeval
    from app.evaluation.ragas_evaluator import evaluate_ragas

    try:
        # Gates our own pipeline calls (retrieval's embedding + generation)
        # through the shared eval rate limiter — see app.evaluation.rate_limit.
        await eval_rate_limiter.acquire()
        context = await retriever.retrieve(case.question)
        context_texts = [chunk.text for chunk in context]
        sources = [chunk.metadata.get("source", "unknown") for chunk in context]

        await eval_rate_limiter.acquire()
        answer = await _generate_answer(case.question, context_texts)

        ragas_scores = await evaluate_ragas(
            case.question, answer, context_texts, case.expected_answer
        )
        deepeval_scores = await evaluate_deepeval(case.question, answer, context_texts)

        return EvalRowResult(
            id=case.id,
            question=case.question,
            question_type=case.question_type,
            difficulty=case.difficulty,
            primary_document=case.primary_document,
            expected_answer=case.expected_answer,
            generated_answer=answer,
            retrieved_sources="; ".join(sources),
            ragas_faithfulness=ragas_scores["ragas_faithfulness"],
            ragas_context_precision=ragas_scores["ragas_context_precision"],
            ragas_context_recall=ragas_scores["ragas_context_recall"],
            ragas_answer_correctness=ragas_scores["ragas_answer_correctness"],
            deepeval_hallucination=deepeval_scores["deepeval_hallucination"],
            deepeval_relevancy=deepeval_scores["deepeval_relevancy"],
            deepeval_bias=deepeval_scores["deepeval_bias"],
        )
    except Exception as exc:
        logger.exception("Evaluation failed for question: %s", case.question)
        return EvalRowResult(
            id=case.id,
            question=case.question,
            question_type=case.question_type,
            difficulty=case.difficulty,
            primary_document=case.primary_document,
            expected_answer=case.expected_answer,
            generated_answer="",
            retrieved_sources="",
            ragas_faithfulness=None,
            ragas_context_precision=None,
            ragas_context_recall=None,
            ragas_answer_correctness=None,
            deepeval_hallucination=None,
            deepeval_relevancy=None,
            deepeval_bias=None,
            error=str(exc),
        )


async def run_evaluation(run_id: str, dataset_path: Path, limit: int | None = None) -> None:
    """Run the evaluation batch for `run_id`, writing rows to CSV as they complete.

    `limit` caps how many rows (from the start of the dataset) are evaluated —
    useful for staying within a small remaining API quota instead of always
    running the full dataset.

    Expects `jobs.create_run(run_id, ...)` to have already been called by the
    caller; mutates that same `EvalRun` object in place so status checks via
    `jobs.get_run` see live progress.
    """
    run = get_run(run_id)
    if run is None:
        logger.error("run_evaluation called for unknown run_id=%s", run_id)
        return

    try:
        cases = load_qa_dataset(dataset_path)
        if limit is not None:
            cases = cases[:limit]
        run.total_cases = len(cases)
        run.status = EvalRunStatus.RUNNING

        settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = settings.eval_results_dir / f"{run_id}.csv"
        run.csv_path = str(csv_path)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()

            for case in cases:
                result = await _evaluate_one(case)
                writer.writerow(asdict(result))
                f.flush()
                run.completed_cases += 1

        run.status = EvalRunStatus.COMPLETED
    except Exception as exc:
        logger.exception("Evaluation run '%s' failed", run_id)
        run.status = EvalRunStatus.FAILED
        run.error = str(exc)
    finally:
        run.finished_at = time.time()
