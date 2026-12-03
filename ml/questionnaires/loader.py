"""Loader and CSV export utilities for NeuroTune questionnaires."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

QUESTIONNAIRES_DIR = Path(__file__).resolve().parent
DEFAULT_QUESTIONNAIRE_PATH = QUESTIONNAIRES_DIR / "questionnaire_v1.json"
DEFAULT_SCHEMA_PATH = QUESTIONNAIRES_DIR / "questionnaire_schema.json"
DEFAULT_SCORING_CONFIG_PATH = QUESTIONNAIRES_DIR / "scoring_config.json"
DEFAULT_MASTER_CSV_PATH = QUESTIONNAIRES_DIR / "questionnaire_master.csv"

CSV_FIELDNAMES = [
    "question_id",
    "question_text",
    "domain",
    "instrument",
    "instrument_version",
    "response_type",
    "options",
    "mutually_exclusive_options",
    "score_mapping",
    "reverse_scoring",
    "recall_period",
    "required",
    "source_reference",
    "permission_status",
    "safety_flag",
    "implementation_status",
]


def _load_json(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_questionnaire(path: Path | str | None = None) -> dict[str, Any]:
    """Load the versioned questionnaire JSON document."""
    return _load_json(path or DEFAULT_QUESTIONNAIRE_PATH)


def load_schema(path: Path | str | None = None) -> dict[str, Any]:
    """Load the JSON Schema Draft 2020-12 definition."""
    return _load_json(path or DEFAULT_SCHEMA_PATH)


def load_scoring_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load the instrument scoring configuration."""
    return _load_json(path or DEFAULT_SCORING_CONFIG_PATH)


def load_questions(
    path: Path | str | None = None,
    *,
    active_only: bool = False,
    domain: str | None = None,
    instrument: str | None = None,
) -> list[dict[str, Any]]:
    """Return questionnaire items with optional status, domain, or instrument filters."""
    questions = load_questionnaire(path)["questions"]
    if active_only:
        questions = [
            q for q in questions if q["implementation_status"] == "active"
        ]
    if domain is not None:
        questions = [q for q in questions if q["domain"] == domain]
    if instrument is not None:
        questions = [q for q in questions if q["instrument"] == instrument]
    return questions


def get_question_map(questions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index questions by unique question_id, raising ValueError on duplicates."""
    question_map: dict[str, dict[str, Any]] = {}
    for question in questions:
        qid = question["question_id"]
        if qid in question_map:
            raise ValueError(f"Duplicate question_id detected: {qid}")
        question_map[qid] = question
    return question_map


def export_master_csv(
    json_path: Path | str | None = None,
    csv_path: Path | str | None = None,
) -> Path:
    """Generate questionnaire_master.csv from questionnaire_v1.json."""
    questionnaire = load_questionnaire(json_path)
    target_path = Path(csv_path or DEFAULT_MASTER_CSV_PATH)
    with target_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for q in questionnaire["questions"]:
            writer.writerow(
                {
                    "question_id": q["question_id"],
                    "question_text": q["question_text"],
                    "domain": q["domain"],
                    "instrument": q["instrument"],
                    "instrument_version": q["instrument_version"],
                    "response_type": q["response_type"],
                    "options": json.dumps(q["options"], ensure_ascii=False),
                    "mutually_exclusive_options": json.dumps(
                        q.get("mutually_exclusive_options", []),
                        ensure_ascii=False,
                    ),
                    "score_mapping": json.dumps(
                        q["score_mapping"], ensure_ascii=False
                    ),
                    "reverse_scoring": str(q["reverse_scoring"]).lower(),
                    "recall_period": q["recall_period"],
                    "required": str(q["required"]).lower(),
                    "source_reference": q["source_reference"],
                    "permission_status": q["permission_status"],
                    "safety_flag": str(q["safety_flag"]).lower(),
                    "implementation_status": q["implementation_status"],
                }
            )
    return target_path


def load_master_csv(csv_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load questionnaire_master.csv and deserialize structured columns."""
    source_path = Path(csv_path or DEFAULT_MASTER_CSV_PATH)
    rows: list[dict[str, Any]] = []
    with source_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: dict[str, Any] = {
                "question_id": row["question_id"],
                "question_text": row["question_text"],
                "domain": row["domain"],
                "instrument": row["instrument"],
                "instrument_version": row["instrument_version"],
                "response_type": row["response_type"],
                "options": json.loads(row["options"]),
                "mutually_exclusive_options": json.loads(
                    row["mutually_exclusive_options"]
                ),
                "score_mapping": json.loads(row["score_mapping"]),
                "reverse_scoring": row["reverse_scoring"] == "true",
                "recall_period": row["recall_period"],
                "required": row["required"] == "true",
                "source_reference": row["source_reference"],
                "permission_status": row["permission_status"],
                "safety_flag": row["safety_flag"] == "true",
                "implementation_status": row["implementation_status"],
            }
            rows.append(parsed)
    return rows
