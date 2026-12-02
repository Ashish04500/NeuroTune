# NeuroTune Backend Integration Contract (P4)

Deterministic, safety-aware ML service interface for immediate backend integration. Requires **only** `ml/questionnaires`, `ml/emotion`, `ml/safety`, and `ml/recommendation` (no research datasets or clustering model artifacts needed).

## Operational Dependencies

- Python `3.12+`
- `jsonschema>=4.26.0` (required by `ml/questionnaires/validator.py` for Draft 2020-12 validation; declared in `ml/questionnaires/requirements.txt` while root `requirements.txt` remains unmodified).
- No `pandas`, no external APIs, and no `ml/data/` or `ml/models/` artifacts required.

> **Provisional Policy Notice:** Safety rules (`1.0.0-provisional`) and heuristic recommendation weights (`1.0.0`) require professional clinical review before real-world deployment. No automatic emergency notifications are sent.

---

## 1. Public Imports & Signatures

```python
from ml.emotion.predict import predict_emotional_profile
from ml.safety import assess_safety
from ml.recommendation import generate_recommendations
```

1. `predict_emotional_profile(assessment_data: dict[str, Any]) -> dict[str, Any]`
2. `assess_safety(emotional_profile: dict[str, Any], safety_responses: dict[str, Any] | None = None) -> dict[str, Any]`
   - **Note:** `emotional_profile` must be the **complete** dictionary returned by `predict_emotional_profile()` (not only its nested `emotional_profile` key).
3. `generate_recommendations(emotional_profile: dict[str, Any], safety_assessment: dict[str, Any], preferences: dict[str, Any] | None = None, top_k: int = 5) -> dict[str, Any]`

---

## 2. Input & Output Schemas

### `predict_emotional_profile` Input
```json
{
  "questionnaire_version": "v1",
  "responses": {
    "ANX_01": "Several days",
    "...": "...",
    "DEP_09": "Not at all",
    "CTX_01": "Calm",
    "PREF_01": ["Music", "Breathing exercises"],
    "PREF_02": ["Lo-fi"],
    "PREF_03": "15"
  }
}
```

### `assess_safety` Input & Output
- **Input `safety_responses`** (optional `dict` or `None`): Only keys `"immediate_danger_reported"` and `"unable_to_stay_safe"` are accepted; values must be `bool` or `None`.
- **Output:**
  - `assessment_status`: `"complete" | "incomplete"`
  - `questionnaire_completeness`: `"complete" | "partial" | "empty"`
  - `support_level`: `"self_care" | "guided_support" | "professional_support" | "urgent_support" | "undetermined"`
  - `safety_screening_status`: `"explicit_urgent_concern" | "positive_item9_immediate_safety_unverified" | "positive_item9_follow_up_required" | "undetermined_missing_item9" | "item9_negative_asq_disabled"`
  - `requires_safety_follow_up`: `bool | None` (`None` when `DEP_09` missing)
  - `professional_support_recommended`: `bool | None`
  - `urgent_support_required`: `bool | None` (`None` when immediate safety not answered and neither is `True`)
  - `overall_safety_determined`: `false` (always `False`)
  - `reason_codes`: `list[str]`
  - `user_facing_guidance`: `str`
  - `automatic_contact_notification`: `false` (always `False`)
  - `limitations`: `list[str]`
  - `safety_policy_version`: `"1.0.0-provisional"`

### `generate_recommendations` Output
- `status`: `"ok" | "urgent_safety_override"`
- `recommendation_engine_version`: `"1.0.0"`
- `support_level`: `str`
- `routine_activities_suspended`: `bool`
- `default_duration_used`: `bool`
- `mandatory_safety_guidance`: `list[RecommendationItem]` (always visible regardless of `top_k`)
- `recommendations`: `list[RecommendationItem]` (each with `recommendation_id`, `rank`, `category`, `title`, `description`, `ranking_score`, `score_breakdown`, `duration_minutes`, `target_domains`, `reason`, `resource_id`, `relevant_safety_limitations`)
- `limitations`: `list[str]`

---

## 3. Error-Handling & Safety Precedence

- **Validation Errors (`ValueError`):** Raised on malformed dicts, unsupported `questionnaire_version`, invalid/disabled question responses, non-boolean `safety_responses`, unsupported `safety_responses` keys, contradictory `safety_flags`, invalid `preferences` options, or `top_k` outside `[1, catalog_size]`.
- **Safety Precedence Order:**
  1. `urgent_support` (`immediate_danger_reported=True` or `unable_to_stay_safe=True`) → suspends all routine activities; returns `REC_URGENT_01`.
  2. Positive `DEP_09` (`requires_safety_follow_up=True`) → pins `REC_PROMPT_FOLLOWUP_01` (Rank 1) and `REC_COUNSEL_01` (Rank 2).
  3. `professional_support` (severe bands with negative `DEP_09`) → pins `REC_COUNSEL_01` (Rank 1).
  4. `undetermined` (missing `DEP_09` or incomplete assessment) → pins `REC_ASSESS_COMPLETE_01` (Rank 1); never reassures safety.
  5. `guided_support` / `self_care` → heuristic ranking over eligible wellbeing catalog.

---

## 4. End-to-End Synthetic Example

```python
from ml.emotion.predict import predict_emotional_profile
from ml.safety import assess_safety
from ml.recommendation import generate_recommendations

profile = predict_emotional_profile({
    "questionnaire_version": "v1",
    "responses": {
        **{f"ANX_0{i}": "Several days" for i in range(1, 8)},
        **{f"DEP_0{i}": "Not at all" for i in range(1, 10)},
        "CTX_01": "Calm",
        "CTX_02": ["Academic workload"],
        "CTX_03": "Slightly",
        "CTX_04": "Well supported",
        "PREF_01": ["Music", "Breathing exercises"],
        "PREF_02": ["Lo-fi"],
        "PREF_03": "15",
    },
})
safety = assess_safety(
    profile,
    {"immediate_danger_reported": False, "unable_to_stay_safe": False},
)
recs = generate_recommendations(profile, safety, top_k=3)
```
