# NeuroTune Emotional Profiling Engine (`ml/emotion`)

Deterministic, rule-based psychometric emotional profiling engine (Phase 2) built directly on top of the Phase 1 `ml/questionnaires` module.

> **Important Notice:** This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system. It does not provide medical diagnoses, treatment prescriptions, or automated emergency contact notifications.

## Core Interface

```python
from ml.emotion import predict_emotional_profile

profile = predict_emotional_profile({
    "questionnaire_version": "v1",
    "responses": {...},
})
```

## Design Rules

1. **Zero Scoring Duplication:** Reuses `load_questionnaire`, `load_scoring_config`, `validate_responses`, `score_instrument`, and `evaluate_safety_flags` from `ml.questionnaires`.
2. **Configuration-Driven Ranges & Bands:** `maximum_score` and `severity_band` are derived from `ml/questionnaires/scoring_config.json`.
3. **Normalized Scores:** Computed as `round((raw_score / maximum_score) * 100, 2)` only for complete, active instruments. Normalized scores represent relative instrument percentages, not probabilities of mental illness or danger.
4. **Disabled & Incomplete Handling:**
   - Disabled instruments (`PSS-10`, `PROMIS Fatigue 4a`, `PROMIS Sleep Disturbance 4a`) return `assessment_status="unavailable"` with `None` scores.
   - Incomplete active instruments return `assessment_status="incomplete"` with `None` totals and `None` normalized scores.
5. **Completeness & Declined Responses:**
   - `status` is `"complete"` (all 23 active items answered), `"partial"` (some active items answered), or `"empty"` (0 active items answered). Disabled questions do not affect completeness.
   - `assessment_completeness` explicitly separates substantive answers (`active_items_substantive`) from declined responses (`active_items_declined`, `"Prefer not to answer"`).
6. **Independent Safety Flags:** `DEP_09` (PHQ-9 item 9) is evaluated independently. Incomplete PHQ-9 responses or low aggregate scores never suppress a positive `DEP_09` safety flag, and negative/missing responses never establish overall safety.

## Running Tests

```powershell
python -m pytest tests/test_questionnaire.py tests/test_emotion.py tests/test_preprocessing.py tests/test_clustering.py -v
```

## Exploratory Clustering (`train.py`, P3.5)

- `ml/emotion/train.py` runs exploratory `KMeans` and `GaussianMixture` (`diag` and shortlisted `full`) experiments on `ml/data/processed/xinxiang_clustering/`.
- Clustering is **independent** of `predict_emotional_profile()` and is restricted to exploratory research; cluster assignments and GMM probabilities never override psychometric scoring or `DEP_09` safety flags.
- Saved model artifacts (`ml/models/clustering_model_v1.joblib`, `ml/models/clustering_model_v1_metadata.json`) are excluded from Git.
