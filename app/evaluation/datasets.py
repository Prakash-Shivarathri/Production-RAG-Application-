"""Loads the labeled evaluation dataset from an Excel file.

Expected columns (header row): ID, Question, Question Type, Difficulty,
Expected Answer / Evaluation Criteria, Primary Document.
"""

import logging
from pathlib import Path

import openpyxl

from app.evaluation.schemas import EvalCase

logger = logging.getLogger(__name__)

_EXPECTED_COLUMNS = {
    "id": "ID",
    "question": "Question",
    "question_type": "Question Type",
    "difficulty": "Difficulty",
    "expected_answer": "Expected Answer / Evaluation Criteria",
    "primary_document": "Primary Document",
}


def load_qa_dataset(path: Path) -> list[EvalCase]:
    """Parse an .xlsx file into a list of `EvalCase` records."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active

    rows = sheet.iter_rows(values_only=True)
    header = [str(cell).strip() if cell is not None else "" for cell in next(rows)]

    missing = [col for col in _EXPECTED_COLUMNS.values() if col not in header]
    if missing:
        raise ValueError(f"Q&A dataset is missing expected column(s): {missing}")

    column_index = {col: header.index(col) for col in _EXPECTED_COLUMNS.values()}

    cases: list[EvalCase] = []
    for row in rows:
        if row is None or all(cell is None for cell in row):
            continue
        cases.append(
            EvalCase(
                id=str(row[column_index[_EXPECTED_COLUMNS["id"]]]),
                question=str(row[column_index[_EXPECTED_COLUMNS["question"]]] or "").strip(),
                question_type=str(
                    row[column_index[_EXPECTED_COLUMNS["question_type"]]] or ""
                ).strip(),
                difficulty=str(row[column_index[_EXPECTED_COLUMNS["difficulty"]]] or "").strip(),
                expected_answer=str(
                    row[column_index[_EXPECTED_COLUMNS["expected_answer"]]] or ""
                ).strip(),
                primary_document=str(
                    row[column_index[_EXPECTED_COLUMNS["primary_document"]]] or ""
                ).strip(),
            )
        )

    logger.info("Loaded %d Q&A cases from %s", len(cases), path)
    return cases
