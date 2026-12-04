"""Exploratory KMeans cluster inference for completed GAD-7/PHQ-9 responses."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.questionnaires import load_questionnaire


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "clustering_model_v1.joblib"
METADATA_PATH = PROJECT_ROOT / "ml" / "models" / "clustering_model_v1_metadata.json"

CLUSTER_PROFILES = {
    0: {
        "label": "Mild mixed symptom pattern",
        "description": (
            "This cluster has relatively low-to-moderate reported anxiety "
            "and depressive symptom responses, with variation across items."
        ),
    },
    1: {
        "label": "Low reported symptom pattern",
        "description": (
            "This cluster has generally low reported anxiety and depressive "
            "symptom responses. A low cluster assignment does not establish "
            "that a person is safe or has no support needs."
        ),
    },
    2: {
        "label": "Elevated mixed symptom pattern",
        "description": (
            "This cluster has higher average reported anxiety and depressive "
            "symptom responses than the other learned clusters."
        ),
    },
}

DISCLAIMER = (
    "Exploratory KMeans grouping trained on a Chinese university research "
    "cohort. It is not a diagnosis, clinical risk score, or treatment decision. "
    "It has not been validated for Indian students. Independent psychometric "
    "scoring and safety assessment take precedence."
)


@lru_cache(maxsize=1)
def _load_model_artifacts() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Trained clustering artifacts are missing. Run the ML training "
            "pipeline before enabling cluster inference."
        )

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if metadata.get("feature_space") != "F1_raw":
        raise ValueError("Unexpected clustering feature space.")
    if metadata.get("preprocessing_transformations", {}).get("type") != "raw_integer_0_to_3":
        raise ValueError("Unsupported clustering preprocessing configuration.")

    feature_order = metadata.get("feature_ordering", [])
    if len(feature_order) != 16 or len(set(feature_order)) != 16:
        raise ValueError("Invalid clustering feature ordering.")

    if not hasattr(model, "predict") or not hasattr(model, "cluster_centers_"):
        raise TypeError("The saved clustering artifact is not a fitted KMeans model.")

    return model, metadata


def predict_cluster_profile(assessment_data: dict[str, Any]) -> dict[str, Any]:
    """Assign a completed questionnaire to an exploratory learned cluster."""

    if not isinstance(assessment_data, dict):
        raise TypeError("assessment_data must be a dictionary.")

    if assessment_data.get("questionnaire_version") != "v1":
        return {
            "status": "not_applicable",
            "reason": "This clustering model supports questionnaire version v1 only.",
            "disclaimer": DISCLAIMER,
        }

    responses = assessment_data.get("responses")
    if not isinstance(responses, dict):
        return {
            "status": "not_applicable",
            "reason": "Questionnaire responses are unavailable.",
            "disclaimer": DISCLAIMER,
        }

    questionnaire = load_questionnaire()
    questions = {
        item["question_id"]: item
        for item in questionnaire["questions"]
    }

    model, metadata = _load_model_artifacts()
    feature_order = metadata["feature_ordering"]
    feature_values: list[int] = []

    for question_id in feature_order:
        question = questions.get(question_id)
        if question is None:
            raise ValueError(f"Questionnaire is missing model feature {question_id}.")

        raw_value = responses.get(question_id)
        if isinstance(raw_value, list) and len(raw_value) == 1:
            raw_value = raw_value[0]

        score_mapping = question.get("score_mapping", {})
        if not isinstance(raw_value, str) or raw_value not in score_mapping:
            return {
                "status": "not_applicable",
                "reason": (
                    f"Required response {question_id} is missing, declined, "
                    "or has an unsupported answer."
                ),
                "disclaimer": DISCLAIMER,
            }

        score = score_mapping[raw_value]
        if not isinstance(score, int) or score not in (0, 1, 2, 3):
            raise ValueError(f"Invalid score mapping for {question_id}.")

        feature_values.append(score)

    vector = np.asarray([feature_values], dtype=np.float64)
    cluster_id = int(model.predict(vector)[0])

    profile = CLUSTER_PROFILES.get(cluster_id)
    if profile is None:
        raise ValueError(f"Unexpected cluster ID returned by model: {cluster_id}")

    return {
        "status": "complete",
        "model_version": metadata["model_version"],
        "algorithm": metadata["algorithm"],
        "cluster_id": cluster_id,
        "profile_label": profile["label"],
        "description": profile["description"],
        "feature_space": metadata["feature_space"],
        "dataset_version": metadata["dataset_version"],
        "is_exploratory": True,
        "disclaimer": DISCLAIMER,
    }
