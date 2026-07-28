"""Evaluation endpoints: trigger a batch RAGAS+DeepEval run against the
labeled Q&A dataset (settings.eval_dataset_path), check its progress, and
download results as CSV.

Runs execute as a background asyncio task since a full pass over the
dataset can take many minutes once every judge-LLM call RAGAS/DeepEval make
internally is factored in, rate-limited to protect Gemini's quota — a
synchronous HTTP request would very likely time out.
"""

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.api.schemas.evaluate import EvalRunResponse, EvalRunStatusResponse
from app.config.settings import settings
from app.evaluation.jobs import create_run, get_run
from app.evaluation.runner import new_run_id, run_evaluation
from app.evaluation.schemas import EvalRunStatus

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/evaluate", response_model=EvalRunResponse, summary="Start a batch evaluation run")
async def start_evaluation(
    limit: int | None = Query(
        default=None, ge=1, description="Only evaluate the first N rows of the dataset"
    ),
) -> EvalRunResponse:
    run_id = new_run_id()
    create_run(run_id, total_cases=0)
    asyncio.create_task(run_evaluation(run_id, settings.eval_dataset_path, limit=limit))
    return EvalRunResponse(run_id=run_id, status=EvalRunStatus.QUEUED.value, total_cases=0)


@router.get(
    "/evaluate/{run_id}",
    response_model=EvalRunStatusResponse,
    summary="Check the status of an evaluation run",
)
async def get_evaluation_status(run_id: str) -> EvalRunStatusResponse:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No evaluation run with id '{run_id}'")
    return EvalRunStatusResponse(
        run_id=run.run_id,
        status=run.status.value,
        total_cases=run.total_cases,
        completed_cases=run.completed_cases,
        error=run.error,
    )


@router.get(
    "/evaluate/{run_id}/download",
    summary="Download the CSV results of an evaluation run (may be partial if still running)",
)
async def download_evaluation_results(run_id: str) -> FileResponse:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No evaluation run with id '{run_id}'")
    if not run.csv_path:
        raise HTTPException(
            status_code=409,
            detail=f"Run '{run_id}' hasn't produced any results yet (status: {run.status.value})",
        )
    return FileResponse(run.csv_path, media_type="text/csv", filename=f"evaluation_{run_id}.csv")
