"""In-memory registry of evaluation runs.

Single-process only — a run's status lives in this dict for the lifetime of
the server process. Fine for a single-worker dev/small-scale deployment; a
multi-worker production deployment would need this backed by a shared store
(e.g. Redis) instead, since each worker process would otherwise have its own
registry.
"""

from app.evaluation.schemas import EvalRun

_runs: dict[str, EvalRun] = {}


def create_run(run_id: str, total_cases: int) -> EvalRun:
    run = EvalRun(run_id=run_id, total_cases=total_cases)
    _runs[run_id] = run
    return run


def get_run(run_id: str) -> EvalRun | None:
    return _runs.get(run_id)
