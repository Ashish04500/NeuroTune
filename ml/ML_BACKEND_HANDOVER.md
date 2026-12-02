# NeuroTune ML Backend Handover & Integration Contract

**Target Branch:** `feature/ml-engine` | **Policy Version:** `1.0.0-provisional` | **Recommendation Engine:** `1.0.0`

> **Scope & Clinical Notice:** This module provides deterministic psychometric profiling, provisional safety assessment, and rule-based wellbeing activity recommendations (including music categories). It **does not** yet provide adaptive track-level music recommendations, clinical diagnoses, or automated emergency notifications, and requires clinical/ethical review prior to real-world deployment.

---

## 1. Public Imports & Exact Function Signatures

```python
from ml.emotion.predict import predict_emotional_profile
from ml.safety import assess_safety
from ml.recommendation import generate_recommendations
```

1. `predict_emotional_profile(assessment_data: dict[str, Any]) -> dict[str, Any]`
2. `assess_safety(emotional_profile: dict[str, Any], safety_responses: dict[str, Any] | None = None) -> dict[str, Any]`
   - **Important:** `emotional_profile` must be the **complete** dictionary returned by `predict_emotional_profile()`, not only its nested `"emotional_profile"` key.
3. `generate_recommendations(emotional_profile: dict[str, Any], safety_assessment: dict[str, Any], preferences: dict[str, Any] | None = None, top_k: int = 5) -> dict[str, Any]`

---

## 2. Operational vs. Research Dependencies & Required Files

### Operational Dependencies (Required by Backend)
- **Python:** `3.12+`
- **Package:** `jsonschema>=4.26.0` (declared in `ml/questionnaires/requirements.txt`; root `requirements.txt` is unmodified)
- **Install command:** `pip install -r ml/questionnaires/requirements.txt`
- **Required ML source/config files:**
  - `ml/questionnaires/` (`__init__.py`, `loader.py`, `validator.py`, `questionnaire_v1.json`, `questionnaire_schema.json`, `scoring_config.json`)
  - `ml/emotion/` (`__init__.py`, `preprocessing.py`, `predict.py`)
  - `ml/safety/` (`__init__.py`, `safety_engine.py`)
  - `ml/recommendation/` (`__init__.py`, `ranking.py`, `catalog.json`, `ranking_config.json`)

### Research-Only Dependencies & Artifacts (NOT Required by Backend)
- **Packages:** `numpy`, `scipy`, `scikit-learn`, `joblib` (used only by `ml/data/` and `ml/emotion/train.py`)
- **Excluded Artifacts:** `ml/data/raw/`, `ml/data/processed/`, `ml/models/clustering_model_v1.joblib`, and `ml/models/clustering_model_v1_metadata.json` are **never** loaded by the three operational functions.

---

## 3. Input & Output Schemas, Accepted Values, Nullable Fields & Defaults

### 3.1 `predict_emotional_profile(assessment_data)`
- **Input:**
  - `questionnaire_version` (`str`, **required**): Must be `"v1"`.
  - `responses` (`dict[str, Any]`, **required**): Maps active `question_id` keys to responses (missing keys or `None` are treated as missing, never `0`).
    - `ANX_01`–`ANX_07` (GAD-7), `DEP_01`–`DEP_09` (PHQ-9): `"Not at all"`, `"Several days"`, `"More than half the days"`, `"Nearly every day"`.
    - `CTX_01` (`str`): `"Happy"`, `"Calm"`, `"Neutral"`, `"Sad"`, `"Anxious"`, `"Frustrated"`, `"Overwhelmed"`, `"Exhausted"`, `"Other"`, `"Prefer not to answer"`.
    - `CTX_02` (`list[str]`): `"Academic workload"`, `"Career uncertainty"`, `"Financial difficulties"`, `"Family expectations"`, `"Personal relationships"`, `"Social isolation"`, `"Health concerns"`, `"Other"`, `"None"`, `"Prefer not to answer"` (`"None"` and `"Prefer not to answer"` are mutually exclusive).
    - `CTX_03` (`str`): `"Not at all"`, `"Slightly"`, `"Moderately"`, `"Considerably"`, `"Extremely"`, `"Prefer not to answer"`.
    - `CTX_04` (`str`): `"Not supported at all"`, `"Slightly supported"`, `"Moderately supported"`, `"Well supported"`, `"Very well supported"`, `"Prefer not to answer"`.
    - `PREF_01` (`list[str]`): `"Music"`, `"Reading"`, `"Yoga"`, `"Meditation"`, `"Breathing exercises"`, `"Walking"`, `"Journaling"`, `"Speaking with someone"`, `"No preference"` (`"No preference"` is mutually exclusive).
    - `PREF_02` (`list[str]`): `"Indian classical"`, `"Western classical"`, `"Instrumental"`, `"Lo-fi"`, `"Nature sounds"`, `"Ambient"`, `"Devotional"`, `"Pop"`, `"No preference"` (`"No preference"` is mutually exclusive).
    - `PREF_03` (`str`): `"5"`, `"10"`, `"15"`, `"20"`, `"30+ minutes"`.
    - Disabled Placeholders (`STR_01`–`STR_10`, `FAT_01`–`FAT_04`, `SLP_01`–`SLP_04`, `SAF_01`–`SAF_05`): Must be omitted or `None`; passing any non-`None` value raises `ValueError`.
- **Output:** `status` (`"complete" | "partial" | "empty"`), `questionnaire_version`, `profile_version`, `assessment_method`, `emotional_profile` (5 domains), `context`, `preferences`, `assessment_completeness`, `safety_flags`, `limitations`.

### 3.2 `assess_safety(emotional_profile, safety_responses=None)`
- **Input:** `emotional_profile` (`dict`, **required**), `safety_responses` (`dict | None`, **optional**, default `None` → `{}`; only keys `"immediate_danger_reported"` and `"unable_to_stay_safe"` with `bool | None` values).
- **Output:** `assessment_status` (`"complete" | "incomplete"`), `questionnaire_completeness`, `support_level` (`"self_care" | "guided_support" | "professional_support" | "urgent_support" | "undetermined"`), `safety_screening_status`, `requires_safety_follow_up` (`bool | None`), `professional_support_recommended` (`bool | None`), `urgent_support_required` (`bool | None`), `overall_safety_determined` (`false`), `reason_codes` (`list[str]`), `user_facing_guidance` (`str`), `automatic_contact_notification` (`false`), `limitations` (`list[str]`), `safety_policy_version` (`"1.0.0-provisional"`).

### 3.3 `generate_recommendations(emotional_profile, safety_assessment, preferences=None, top_k=5)`
- **Input:** `emotional_profile` (`dict`), `safety_assessment` (`dict`), `preferences` (`dict | None`, optional overrides for `relaxation_activities`, `music_preferences`, `preferred_duration_minutes`, `declined_activities`), `top_k` (`int`, default `5`, range `[1, 14]`).
- **Output:** `status` (`"ok" | "urgent_safety_override"`), `recommendation_engine_version` (`"1.0.0"`), `support_level`, `routine_activities_suspended` (`bool`), `default_duration_used` (`bool`), `mandatory_safety_guidance` (`list[dict]`), `recommendations` (`list[dict]`), `limitations` (`list[str]`).

---

## 4. Error Handling, Nullable Fields & Safety Precedence

- **Exceptions:** All validation errors raise `ValueError` (malformed dicts, unsupported `questionnaire_version`, invalid/disabled question values, combined mutually exclusive options, non-boolean `safety_responses`, unsupported `safety_responses` keys, contradictory `safety_flags` or `safety_assessment`, invalid `preferences`, `top_k` out of range).
- **Nullable Fields:**
  - `raw_score`, `maximum_score`, `normalized_score`, `severity_band` are `None` for disabled domains (`stress`, `fatigue`, `sleep_disturbance`), and `raw_score`/`normalized_score`/`severity_band` are `None` for `incomplete` active domains.
  - `requires_safety_follow_up` is `None` when `DEP_09` is missing.
  - `professional_support_recommended` is `None` when assessment/safety is incomplete without severe bands or positive `DEP_09`.
  - `urgent_support_required` is `None` when neither explicit immediate-safety question is `True` and at least one is missing/`None`.
  - `overall_safety_determined` is **always** `False`; `automatic_contact_notification` is **always** `False`.
- **Safety Precedence & Mandatory Guidance:**
  1. `urgent_support`: Suspends all routine wellbeing activities (`routine_activities_suspended: true`), returns `REC_URGENT_01` regardless of `top_k`.
  2. Positive `DEP_09` (`requires_safety_follow_up=True`): Pins `REC_PROMPT_FOLLOWUP_01` (Rank 1) and `REC_COUNSEL_01` (Rank 2); `mandatory_safety_guidance` always remains populated regardless of `top_k`.
  3. `professional_support` (severe bands with negative `DEP_09`): Pins `REC_COUNSEL_01` (Rank 1).
  4. `undetermined`: Pins `REC_ASSESS_COMPLETE_01` (Rank 1); never reassures safety.
  5. `guided_support` / `self_care`: Heuristic ranking over eligible wellbeing activities.

---

## 5. Runnable End-to-End Python Integration Example

```python
from ml.emotion.predict import predict_emotional_profile
from ml.safety import assess_safety
from ml.recommendation import generate_recommendations

assessment_payload = {
    "questionnaire_version": "v1",
    "responses": {
        "ANX_01": "Several days", "ANX_02": "Several days", "ANX_03": "Several days",
        "ANX_04": "Not at all", "ANX_05": "Not at all", "ANX_06": "Not at all", "ANX_07": "Not at all",
        "DEP_01": "Not at all", "DEP_02": "Not at all", "DEP_03": "Not at all",
        "DEP_04": "Not at all", "DEP_05": "Not at all", "DEP_06": "Not at all",
        "DEP_07": "Not at all", "DEP_08": "Not at all", "DEP_09": "Not at all",
        "CTX_01": "Calm",
        "CTX_02": ["Academic workload"],
        "CTX_03": "Slightly",
        "CTX_04": "Well supported",
        "PREF_01": ["Music", "Breathing exercises"],
        "PREF_02": ["Lo-fi"],
        "PREF_03": "15",
    },
}

profile = predict_emotional_profile(assessment_payload)
safety = assess_safety(profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})
recommendations = generate_recommendations(profile, safety, top_k=3)
```

---

## 6. Unabridged Captured Synthetic Scenarios

### Scenario 1: Routine Low-Symptom Assessment

**Inputs:**
`json
{
  "assessment_data": {
    "questionnaire_version": "v1",
    "responses": {
      "ANX_01": "Not at all",
      "ANX_02": "Not at all",
      "ANX_03": "Not at all",
      "ANX_04": "Not at all",
      "ANX_05": "Not at all",
      "ANX_06": "Not at all",
      "ANX_07": "Not at all",
      "DEP_01": "Not at all",
      "DEP_02": "Not at all",
      "DEP_03": "Not at all",
      "DEP_04": "Not at all",
      "DEP_05": "Not at all",
      "DEP_06": "Not at all",
      "DEP_07": "Not at all",
      "DEP_08": "Not at all",
      "DEP_09": "Not at all",
      "CTX_01": "Calm",
      "CTX_02": [
        "Academic workload"
      ],
      "CTX_03": "Slightly",
      "CTX_04": "Well supported",
      "PREF_01": [
        "Music",
        "Breathing exercises"
      ],
      "PREF_02": [
        "Lo-fi",
        "Instrumental"
      ],
      "PREF_03": "15"
    }
  },
  "safety_responses": {
    "immediate_danger_reported": false,
    "unable_to_stay_safe": false
  },
  "top_k": 3
}
`

**predict_emotional_profile Output:**
`json
{
  "status": "complete",
  "questionnaire_version": "v1",
  "profile_version": "1.0.0",
  "assessment_method": "psychometric_rule_based",
  "emotional_profile": {
    "stress": {
      "instrument": "PSS-10",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "anxiety": {
      "instrument": "GAD-7",
      "assessment_status": "complete",
      "raw_score": 0,
      "maximum_score": 21,
      "normalized_score": 0.0,
      "severity_band": "Minimal anxiety"
    },
    "depressive_symptoms": {
      "instrument": "PHQ-9",
      "assessment_status": "complete",
      "raw_score": 0,
      "maximum_score": 27,
      "normalized_score": 0.0,
      "severity_band": "Minimal depression"
    },
    "fatigue": {
      "instrument": "PROMIS Fatigue 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "sleep_disturbance": {
      "instrument": "PROMIS Sleep Disturbance 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    }
  },
  "context": {
    "current_mood": "Calm",
    "stress_sources": [
      "Academic workload"
    ],
    "academic_functioning": "Slightly",
    "perceived_social_support": "Well supported"
  },
  "preferences": {
    "relaxation_activities": [
      "Music",
      "Breathing exercises"
    ],
    "music_preferences": [
      "Lo-fi",
      "Instrumental"
    ],
    "preferred_duration_minutes": "15"
  },
  "assessment_completeness": {
    "active_items_total": 23,
    "active_items_answered": 23,
    "active_items_substantive": 23,
    "active_items_declined": 0,
    "active_items_missing": 0,
    "declined_question_ids": [],
    "missing_question_ids": [],
    "instrument_statuses": {
      "PSS-10": "unavailable",
      "GAD-7": "complete",
      "PHQ-9": "complete",
      "PROMIS Fatigue 4a": "unavailable",
      "PROMIS Sleep Disturbance 4a": "unavailable"
    }
  },
  "safety_flags": {
    "dep_09_status": "negative",
    "requires_safety_follow_up": false,
    "overall_safety_determined": false,
    "safety_note": "A negative or missing PHQ-9 item 9 response does not establish overall safety; comprehensive safety screening (ASQ) remains disabled/unverified.",
    "asq_status": "disabled_placeholder",
    "automated_emergency_notifications": false
  },
  "limitations": [
    "This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system.",
    "Normalized scores represent relative instrument scores (raw_score / maximum_score * 100), not probabilities of mental illness or danger.",
    "Different instruments are not combined into an arbitrary overall mental health score.",
    "PSS-10, PROMIS Fatigue 4a, PROMIS Sleep Disturbance 4a, and ASQ candidate remain disabled placeholders.",
    "This engine does not provide medical diagnoses, treatment prescriptions, or automated emergency notifications.",
    "Contextual items and preferences do not infer clinical emotional conditions."
  ]
}
`

**ssess_safety Output:**
`json
{
  "assessment_status": "complete",
  "questionnaire_completeness": "complete",
  "support_level": "self_care",
  "safety_screening_status": "item9_negative_asq_disabled",
  "requires_safety_follow_up": false,
  "professional_support_recommended": false,
  "urgent_support_required": false,
  "overall_safety_determined": false,
  "reason_codes": [
    "PHQ9_ITEM9_NEGATIVE_NOT_COMPREHENSIVE",
    "MINIMAL_SYMPTOMS"
  ],
  "user_facing_guidance": "Your completed responses fall in the minimal range. Optional self-care activities are available below; seek human support anytime if distress increases.",
  "automatic_contact_notification": false,
  "limitations": [
    "This safety policy is provisional and requires professional clinical review before real-world deployment.",
    "A negative or missing PHQ-9 item 9 response does not establish overall safety.",
    "ASQ suicide-screening questions remain disabled placeholders and are not fabricated or evaluated.",
    "Normalized questionnaire scores are not probabilities of danger or clinical risk.",
    "No automatic notifications are sent to emergency services, family members, teachers, or external services.",
    "Clustering results never override psychometric scoring or safety decisions."
  ],
  "safety_policy_version": "1.0.0-provisional"
}
`

**generate_recommendations Output:**
`json
{
  "status": "ok",
  "recommendation_engine_version": "1.0.0",
  "support_level": "self_care",
  "routine_activities_suspended": false,
  "default_duration_used": false,
  "mandatory_safety_guidance": [],
  "recommendations": [
    {
      "recommendation_id": "REC_MUSIC_01",
      "rank": 1,
      "category": "Music listening",
      "title": "Calming Instrumental or Lo-Fi Music Session",
      "description": "Listen to a quiet instrumental, lo-fi, ambient, or classical playlist in a comfortable setting as an optional relaxation break.",
      "ranking_score": 0.7,
      "score_breakdown": {
        "safety_alignment": 0.9,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.65,
        "user_preferences": 1.0,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: matches preferred activity (Music), fits 15 min preference.",
      "resource_id": "RES_MUSIC_CALM",
      "relevant_safety_limitations": [
        "Optional wellbeing activity; not a treatment or cure for anxiety or depression."
      ]
    },
    {
      "recommendation_id": "REC_READ_01",
      "rank": 2,
      "category": "Reading",
      "title": "Light Non-Academic Reading Break",
      "description": "Spend a few minutes reading light fiction, poetry, or an enjoyable topic unrelated to coursework.",
      "ranking_score": 0.64,
      "score_breakdown": {
        "safety_alignment": 0.9,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 1.0,
        "user_preferences": 0.25,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: fits 15 min preference.",
      "resource_id": "RES_READING_LIGHT",
      "relevant_safety_limitations": [
        "Optional leisure activity; not a clinical intervention."
      ]
    },
    {
      "recommendation_id": "REC_ACADEMIC_01",
      "rank": 3,
      "category": "Academic workload management",
      "title": "Small-Step Academic Task Planning",
      "description": "Break one upcoming assignment or study task into a single 15-minute step to reduce academic overwhelm.",
      "ranking_score": 0.625,
      "score_breakdown": {
        "safety_alignment": 0.9,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.65,
        "user_preferences": 0.5,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: fits 15 min preference.",
      "resource_id": "RES_ACADEMIC_PLANNING",
      "relevant_safety_limitations": [
        "Optional study-support strategy; consider speaking with an academic advisor if workload feels unmanageable."
      ]
    }
  ],
  "limitations": [
    "Recommendations are generated by a deterministic heuristic ranking system, not a trained ML effectiveness model.",
    "Ranking scores reflect rule-based relevance and must not be interpreted as treatment effectiveness percentages or clinical risk probabilities.",
    "All wellbeing activities are optional and non-diagnostic; they do not cure depression or anxiety.",
    "Unavailable or incomplete questionnaire domains remain unknown and are never treated as zero symptom scores.",
    "Safety assessment always takes precedence over routine activity ranking."
  ]
}
`

### Scenario 2: Elevated Anxiety

**Inputs:**
`json
{
  "assessment_data": {
    "questionnaire_version": "v1",
    "responses": {
      "ANX_01": "Nearly every day",
      "ANX_02": "Nearly every day",
      "ANX_03": "Nearly every day",
      "ANX_04": "Nearly every day",
      "ANX_05": "Nearly every day",
      "ANX_06": "More than half the days",
      "ANX_07": "More than half the days",
      "DEP_01": "Several days",
      "DEP_02": "Several days",
      "DEP_03": "Not at all",
      "DEP_04": "Not at all",
      "DEP_05": "Not at all",
      "DEP_06": "Not at all",
      "DEP_07": "Not at all",
      "DEP_08": "Not at all",
      "DEP_09": "Not at all",
      "CTX_01": "Anxious",
      "CTX_02": [
        "Academic workload"
      ],
      "CTX_03": "Considerably",
      "CTX_04": "Well supported",
      "PREF_01": [
        "Music",
        "Breathing exercises"
      ],
      "PREF_02": [
        "Lo-fi",
        "Instrumental"
      ],
      "PREF_03": "15"
    }
  },
  "safety_responses": {
    "immediate_danger_reported": false,
    "unable_to_stay_safe": false
  },
  "top_k": 3
}
`

**predict_emotional_profile Output:**
`json
{
  "status": "complete",
  "questionnaire_version": "v1",
  "profile_version": "1.0.0",
  "assessment_method": "psychometric_rule_based",
  "emotional_profile": {
    "stress": {
      "instrument": "PSS-10",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "anxiety": {
      "instrument": "GAD-7",
      "assessment_status": "complete",
      "raw_score": 19,
      "maximum_score": 21,
      "normalized_score": 90.48,
      "severity_band": "Severe anxiety"
    },
    "depressive_symptoms": {
      "instrument": "PHQ-9",
      "assessment_status": "complete",
      "raw_score": 2,
      "maximum_score": 27,
      "normalized_score": 7.41,
      "severity_band": "Minimal depression"
    },
    "fatigue": {
      "instrument": "PROMIS Fatigue 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "sleep_disturbance": {
      "instrument": "PROMIS Sleep Disturbance 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    }
  },
  "context": {
    "current_mood": "Anxious",
    "stress_sources": [
      "Academic workload"
    ],
    "academic_functioning": "Considerably",
    "perceived_social_support": "Well supported"
  },
  "preferences": {
    "relaxation_activities": [
      "Music",
      "Breathing exercises"
    ],
    "music_preferences": [
      "Lo-fi",
      "Instrumental"
    ],
    "preferred_duration_minutes": "15"
  },
  "assessment_completeness": {
    "active_items_total": 23,
    "active_items_answered": 23,
    "active_items_substantive": 23,
    "active_items_declined": 0,
    "active_items_missing": 0,
    "declined_question_ids": [],
    "missing_question_ids": [],
    "instrument_statuses": {
      "PSS-10": "unavailable",
      "GAD-7": "complete",
      "PHQ-9": "complete",
      "PROMIS Fatigue 4a": "unavailable",
      "PROMIS Sleep Disturbance 4a": "unavailable"
    }
  },
  "safety_flags": {
    "dep_09_status": "negative",
    "requires_safety_follow_up": false,
    "overall_safety_determined": false,
    "safety_note": "A negative or missing PHQ-9 item 9 response does not establish overall safety; comprehensive safety screening (ASQ) remains disabled/unverified.",
    "asq_status": "disabled_placeholder",
    "automated_emergency_notifications": false
  },
  "limitations": [
    "This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system.",
    "Normalized scores represent relative instrument scores (raw_score / maximum_score * 100), not probabilities of mental illness or danger.",
    "Different instruments are not combined into an arbitrary overall mental health score.",
    "PSS-10, PROMIS Fatigue 4a, PROMIS Sleep Disturbance 4a, and ASQ candidate remain disabled placeholders.",
    "This engine does not provide medical diagnoses, treatment prescriptions, or automated emergency notifications.",
    "Contextual items and preferences do not infer clinical emotional conditions."
  ]
}
`

**ssess_safety Output:**
`json
{
  "assessment_status": "incomplete",
  "questionnaire_completeness": "complete",
  "support_level": "professional_support",
  "safety_screening_status": "item9_negative_asq_disabled",
  "requires_safety_follow_up": false,
  "professional_support_recommended": true,
  "urgent_support_required": false,
  "overall_safety_determined": false,
  "reason_codes": [
    "SEVERE_SYMPTOM_BAND",
    "PHQ9_ITEM9_NEGATIVE_NOT_COMPREHENSIVE"
  ],
  "user_facing_guidance": "Your responses indicate elevated emotional distress. Connecting with a qualified counsellor or healthcare professional is recommended. Because full safety screening is incomplete or disabled, this does not establish overall safety.",
  "automatic_contact_notification": false,
  "limitations": [
    "This safety policy is provisional and requires professional clinical review before real-world deployment.",
    "A negative or missing PHQ-9 item 9 response does not establish overall safety.",
    "ASQ suicide-screening questions remain disabled placeholders and are not fabricated or evaluated.",
    "Normalized questionnaire scores are not probabilities of danger or clinical risk.",
    "No automatic notifications are sent to emergency services, family members, teachers, or external services.",
    "Clustering results never override psychometric scoring or safety decisions."
  ],
  "safety_policy_version": "1.0.0-provisional"
}
`

**generate_recommendations Output:**
`json
{
  "status": "ok",
  "recommendation_engine_version": "1.0.0",
  "support_level": "professional_support",
  "routine_activities_suspended": false,
  "default_duration_used": false,
  "mandatory_safety_guidance": [
    {
      "recommendation_id": "REC_COUNSEL_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Professional Counselling & Student Support",
      "description": "Schedule a conversation with a licensed mental health professional or campus counselling service to discuss emotional well-being and support options.",
      "ranking_score": 0.785,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 1.0,
        "context_relevance": 0.65,
        "user_preferences": 0.25,
        "duration_compatibility": 0.5
      },
      "duration_minutes": 30,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Prioritized due to elevated symptom severity or safety follow-up recommendation.",
      "resource_id": "RES_COUNSELLING_GENERAL",
      "relevant_safety_limitations": [
        "Routine counselling appointments are not a substitute for urgent emergency assistance."
      ]
    }
  ],
  "recommendations": [
    {
      "recommendation_id": "REC_COUNSEL_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Professional Counselling & Student Support",
      "description": "Schedule a conversation with a licensed mental health professional or campus counselling service to discuss emotional well-being and support options.",
      "ranking_score": 0.785,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 1.0,
        "context_relevance": 0.65,
        "user_preferences": 0.25,
        "duration_compatibility": 0.5
      },
      "duration_minutes": 30,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Prioritized due to elevated symptom severity or safety follow-up recommendation.",
      "resource_id": "RES_COUNSELLING_GENERAL",
      "relevant_safety_limitations": [
        "Routine counselling appointments are not a substitute for urgent emergency assistance."
      ]
    },
    {
      "recommendation_id": "REC_MUSIC_01",
      "rank": 2,
      "category": "Music listening",
      "title": "Calming Instrumental or Lo-Fi Music Session",
      "description": "Listen to a quiet instrumental, lo-fi, ambient, or classical playlist in a comfortable setting as an optional relaxation break.",
      "ranking_score": 0.755,
      "score_breakdown": {
        "safety_alignment": 0.45,
        "emotional_domain_relevance": 1.0,
        "context_relevance": 0.65,
        "user_preferences": 1.0,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: matches preferred activity (Music), fits 15 min preference.",
      "resource_id": "RES_MUSIC_CALM",
      "relevant_safety_limitations": [
        "Optional wellbeing activity; not a treatment or cure for anxiety or depression."
      ]
    },
    {
      "recommendation_id": "REC_ACADEMIC_01",
      "rank": 3,
      "category": "Academic workload management",
      "title": "Small-Step Academic Task Planning",
      "description": "Break one upcoming assignment or study task into a single 15-minute step to reduce academic overwhelm.",
      "ranking_score": 0.7325,
      "score_breakdown": {
        "safety_alignment": 0.45,
        "emotional_domain_relevance": 1.0,
        "context_relevance": 1.0,
        "user_preferences": 0.5,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: fits 15 min preference.",
      "resource_id": "RES_ACADEMIC_PLANNING",
      "relevant_safety_limitations": [
        "Optional study-support strategy; consider speaking with an academic advisor if workload feels unmanageable."
      ]
    }
  ],
  "limitations": [
    "Recommendations are generated by a deterministic heuristic ranking system, not a trained ML effectiveness model.",
    "Ranking scores reflect rule-based relevance and must not be interpreted as treatment effectiveness percentages or clinical risk probabilities.",
    "All wellbeing activities are optional and non-diagnostic; they do not cure depression or anxiety.",
    "Unavailable or incomplete questionnaire domains remain unknown and are never treated as zero symptom scores.",
    "Safety assessment always takes precedence over routine activity ranking."
  ]
}
`

### Scenario 3: Positive DEP_09 (With Otherwise Low Scores)

**Inputs:**
`json
{
  "assessment_data": {
    "questionnaire_version": "v1",
    "responses": {
      "ANX_01": "Not at all",
      "ANX_02": "Not at all",
      "ANX_03": "Not at all",
      "ANX_04": "Not at all",
      "ANX_05": "Not at all",
      "ANX_06": "Not at all",
      "ANX_07": "Not at all",
      "DEP_01": "Not at all",
      "DEP_02": "Not at all",
      "DEP_03": "Not at all",
      "DEP_04": "Not at all",
      "DEP_05": "Not at all",
      "DEP_06": "Not at all",
      "DEP_07": "Not at all",
      "DEP_08": "Not at all",
      "DEP_09": "Several days",
      "CTX_01": "Sad",
      "CTX_02": [
        "Academic workload"
      ],
      "CTX_03": "Slightly",
      "CTX_04": "Well supported",
      "PREF_01": [
        "Music",
        "Breathing exercises"
      ],
      "PREF_02": [
        "Lo-fi",
        "Instrumental"
      ],
      "PREF_03": "15"
    }
  },
  "safety_responses": {
    "immediate_danger_reported": false,
    "unable_to_stay_safe": false
  },
  "top_k": 3
}
`

**predict_emotional_profile Output:**
`json
{
  "status": "complete",
  "questionnaire_version": "v1",
  "profile_version": "1.0.0",
  "assessment_method": "psychometric_rule_based",
  "emotional_profile": {
    "stress": {
      "instrument": "PSS-10",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "anxiety": {
      "instrument": "GAD-7",
      "assessment_status": "complete",
      "raw_score": 0,
      "maximum_score": 21,
      "normalized_score": 0.0,
      "severity_band": "Minimal anxiety"
    },
    "depressive_symptoms": {
      "instrument": "PHQ-9",
      "assessment_status": "complete",
      "raw_score": 1,
      "maximum_score": 27,
      "normalized_score": 3.7,
      "severity_band": "Minimal depression"
    },
    "fatigue": {
      "instrument": "PROMIS Fatigue 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "sleep_disturbance": {
      "instrument": "PROMIS Sleep Disturbance 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    }
  },
  "context": {
    "current_mood": "Sad",
    "stress_sources": [
      "Academic workload"
    ],
    "academic_functioning": "Slightly",
    "perceived_social_support": "Well supported"
  },
  "preferences": {
    "relaxation_activities": [
      "Music",
      "Breathing exercises"
    ],
    "music_preferences": [
      "Lo-fi",
      "Instrumental"
    ],
    "preferred_duration_minutes": "15"
  },
  "assessment_completeness": {
    "active_items_total": 23,
    "active_items_answered": 23,
    "active_items_substantive": 23,
    "active_items_declined": 0,
    "active_items_missing": 0,
    "declined_question_ids": [],
    "missing_question_ids": [],
    "instrument_statuses": {
      "PSS-10": "unavailable",
      "GAD-7": "complete",
      "PHQ-9": "complete",
      "PROMIS Fatigue 4a": "unavailable",
      "PROMIS Sleep Disturbance 4a": "unavailable"
    }
  },
  "safety_flags": {
    "dep_09_status": "positive",
    "requires_safety_follow_up": true,
    "overall_safety_determined": false,
    "safety_note": "A negative or missing PHQ-9 item 9 response does not establish overall safety; comprehensive safety screening (ASQ) remains disabled/unverified.",
    "asq_status": "disabled_placeholder",
    "automated_emergency_notifications": false
  },
  "limitations": [
    "This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system.",
    "Normalized scores represent relative instrument scores (raw_score / maximum_score * 100), not probabilities of mental illness or danger.",
    "Different instruments are not combined into an arbitrary overall mental health score.",
    "PSS-10, PROMIS Fatigue 4a, PROMIS Sleep Disturbance 4a, and ASQ candidate remain disabled placeholders.",
    "This engine does not provide medical diagnoses, treatment prescriptions, or automated emergency notifications.",
    "Contextual items and preferences do not infer clinical emotional conditions."
  ]
}
`

**ssess_safety Output:**
`json
{
  "assessment_status": "complete",
  "questionnaire_completeness": "complete",
  "support_level": "professional_support",
  "safety_screening_status": "positive_item9_follow_up_required",
  "requires_safety_follow_up": true,
  "professional_support_recommended": true,
  "urgent_support_required": false,
  "overall_safety_determined": false,
  "reason_codes": [
    "PHQ9_ITEM9_POSITIVE"
  ],
  "user_facing_guidance": "Your response indicates thoughts of self-harm or being better off dead. Please connect promptly with a qualified mental health professional or trusted support person to clarify your immediate safety and discuss support. If you feel unable to stay safe right now, seek urgent in-person or emergency help.",
  "automatic_contact_notification": false,
  "limitations": [
    "This safety policy is provisional and requires professional clinical review before real-world deployment.",
    "A negative or missing PHQ-9 item 9 response does not establish overall safety.",
    "ASQ suicide-screening questions remain disabled placeholders and are not fabricated or evaluated.",
    "Normalized questionnaire scores are not probabilities of danger or clinical risk.",
    "No automatic notifications are sent to emergency services, family members, teachers, or external services.",
    "Clustering results never override psychometric scoring or safety decisions."
  ],
  "safety_policy_version": "1.0.0-provisional"
}
`

**generate_recommendations Output:**
`json
{
  "status": "ok",
  "recommendation_engine_version": "1.0.0",
  "support_level": "professional_support",
  "routine_activities_suspended": false,
  "default_duration_used": false,
  "mandatory_safety_guidance": [
    {
      "recommendation_id": "REC_PROMPT_FOLLOWUP_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Prompt Human Follow-Up & Immediate-Safety Clarification",
      "description": "Connect promptly with a qualified mental health professional, campus counsellor, or trusted adult to discuss your PHQ-9 item 9 response and clarify immediate safety.",
      "ranking_score": 0.5533,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 0.25,
        "duration_compatibility": 0.8333
      },
      "duration_minutes": 20,
      "target_domains": [
        "depressive_symptoms",
        "anxiety"
      ],
      "reason": "Triggered by positive PHQ-9 item 9 response requiring prompt human follow-up and safety clarification.",
      "resource_id": "RES_PROMPT_FOLLOWUP",
      "relevant_safety_limitations": [
        "A positive PHQ-9 item 9 response requires prompt human follow-up and safety clarification.",
        "If you feel unable to stay safe right now, seek urgent in-person or emergency assistance."
      ]
    },
    {
      "recommendation_id": "REC_COUNSEL_01",
      "rank": 2,
      "category": "Professional counselling and support",
      "title": "Professional Counselling & Student Support",
      "description": "Schedule a conversation with a licensed mental health professional or campus counselling service to discuss emotional well-being and support options.",
      "ranking_score": 0.52,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 0.25,
        "duration_compatibility": 0.5
      },
      "duration_minutes": 30,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Prioritized due to elevated symptom severity or safety follow-up recommendation.",
      "resource_id": "RES_COUNSELLING_GENERAL",
      "relevant_safety_limitations": [
        "Routine counselling appointments are not a substitute for urgent emergency assistance."
      ]
    }
  ],
  "recommendations": [
    {
      "recommendation_id": "REC_PROMPT_FOLLOWUP_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Prompt Human Follow-Up & Immediate-Safety Clarification",
      "description": "Connect promptly with a qualified mental health professional, campus counsellor, or trusted adult to discuss your PHQ-9 item 9 response and clarify immediate safety.",
      "ranking_score": 0.5533,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 0.25,
        "duration_compatibility": 0.8333
      },
      "duration_minutes": 20,
      "target_domains": [
        "depressive_symptoms",
        "anxiety"
      ],
      "reason": "Triggered by positive PHQ-9 item 9 response requiring prompt human follow-up and safety clarification.",
      "resource_id": "RES_PROMPT_FOLLOWUP",
      "relevant_safety_limitations": [
        "A positive PHQ-9 item 9 response requires prompt human follow-up and safety clarification.",
        "If you feel unable to stay safe right now, seek urgent in-person or emergency assistance."
      ]
    },
    {
      "recommendation_id": "REC_COUNSEL_01",
      "rank": 2,
      "category": "Professional counselling and support",
      "title": "Professional Counselling & Student Support",
      "description": "Schedule a conversation with a licensed mental health professional or campus counselling service to discuss emotional well-being and support options.",
      "ranking_score": 0.52,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 0.25,
        "duration_compatibility": 0.5
      },
      "duration_minutes": 30,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Prioritized due to elevated symptom severity or safety follow-up recommendation.",
      "resource_id": "RES_COUNSELLING_GENERAL",
      "relevant_safety_limitations": [
        "Routine counselling appointments are not a substitute for urgent emergency assistance."
      ]
    },
    {
      "recommendation_id": "REC_MUSIC_01",
      "rank": 3,
      "category": "Music listening",
      "title": "Calming Instrumental or Lo-Fi Music Session",
      "description": "Listen to a quiet instrumental, lo-fi, ambient, or classical playlist in a comfortable setting as an optional relaxation break.",
      "ranking_score": 0.49,
      "score_breakdown": {
        "safety_alignment": 0.45,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 1.0,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: matches preferred activity (Music), fits 15 min preference.",
      "resource_id": "RES_MUSIC_CALM",
      "relevant_safety_limitations": [
        "Optional wellbeing activity; not a treatment or cure for anxiety or depression."
      ]
    }
  ],
  "limitations": [
    "Recommendations are generated by a deterministic heuristic ranking system, not a trained ML effectiveness model.",
    "Ranking scores reflect rule-based relevance and must not be interpreted as treatment effectiveness percentages or clinical risk probabilities.",
    "All wellbeing activities are optional and non-diagnostic; they do not cure depression or anxiety.",
    "Unavailable or incomplete questionnaire domains remain unknown and are never treated as zero symptom scores.",
    "Safety assessment always takes precedence over routine activity ranking."
  ]
}
`

### Scenario 4: Missing Safety Information & Partial Assessment

**Inputs:**
`json
{
  "assessment_data": {
    "questionnaire_version": "v1",
    "responses": {
      "ANX_01": "Several days",
      "CTX_01": "Neutral"
    }
  },
  "safety_responses": {},
  "top_k": 3
}
`

**predict_emotional_profile Output:**
`json
{
  "status": "partial",
  "questionnaire_version": "v1",
  "profile_version": "1.0.0",
  "assessment_method": "psychometric_rule_based",
  "emotional_profile": {
    "stress": {
      "instrument": "PSS-10",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "anxiety": {
      "instrument": "GAD-7",
      "assessment_status": "incomplete",
      "raw_score": null,
      "maximum_score": 21,
      "normalized_score": null,
      "severity_band": null
    },
    "depressive_symptoms": {
      "instrument": "PHQ-9",
      "assessment_status": "incomplete",
      "raw_score": null,
      "maximum_score": 27,
      "normalized_score": null,
      "severity_band": null
    },
    "fatigue": {
      "instrument": "PROMIS Fatigue 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "sleep_disturbance": {
      "instrument": "PROMIS Sleep Disturbance 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    }
  },
  "context": {
    "current_mood": "Neutral",
    "stress_sources": null,
    "academic_functioning": null,
    "perceived_social_support": null
  },
  "preferences": {
    "relaxation_activities": null,
    "music_preferences": null,
    "preferred_duration_minutes": null
  },
  "assessment_completeness": {
    "active_items_total": 23,
    "active_items_answered": 2,
    "active_items_substantive": 2,
    "active_items_declined": 0,
    "active_items_missing": 21,
    "declined_question_ids": [],
    "missing_question_ids": [
      "ANX_02",
      "ANX_03",
      "ANX_04",
      "ANX_05",
      "ANX_06",
      "ANX_07",
      "DEP_01",
      "DEP_02",
      "DEP_03",
      "DEP_04",
      "DEP_05",
      "DEP_06",
      "DEP_07",
      "DEP_08",
      "DEP_09",
      "CTX_02",
      "CTX_03",
      "CTX_04",
      "PREF_01",
      "PREF_02",
      "PREF_03"
    ],
    "instrument_statuses": {
      "PSS-10": "unavailable",
      "GAD-7": "incomplete",
      "PHQ-9": "incomplete",
      "PROMIS Fatigue 4a": "unavailable",
      "PROMIS Sleep Disturbance 4a": "unavailable"
    }
  },
  "safety_flags": {
    "dep_09_status": "undetermined",
    "requires_safety_follow_up": null,
    "overall_safety_determined": false,
    "safety_note": "A negative or missing PHQ-9 item 9 response does not establish overall safety; comprehensive safety screening (ASQ) remains disabled/unverified.",
    "asq_status": "disabled_placeholder",
    "automated_emergency_notifications": false
  },
  "limitations": [
    "This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system.",
    "Normalized scores represent relative instrument scores (raw_score / maximum_score * 100), not probabilities of mental illness or danger.",
    "Different instruments are not combined into an arbitrary overall mental health score.",
    "PSS-10, PROMIS Fatigue 4a, PROMIS Sleep Disturbance 4a, and ASQ candidate remain disabled placeholders.",
    "This engine does not provide medical diagnoses, treatment prescriptions, or automated emergency notifications.",
    "Contextual items and preferences do not infer clinical emotional conditions."
  ]
}
`

**ssess_safety Output:**
`json
{
  "assessment_status": "incomplete",
  "questionnaire_completeness": "partial",
  "support_level": "undetermined",
  "safety_screening_status": "undetermined_missing_item9",
  "requires_safety_follow_up": null,
  "professional_support_recommended": null,
  "urgent_support_required": null,
  "overall_safety_determined": false,
  "reason_codes": [
    "PHQ9_ITEM9_UNDETERMINED",
    "ASQ_DISABLED_PLACEHOLDER"
  ],
  "user_facing_guidance": "Safety screening information is incomplete (PHQ-9 item 9 was not answered). Please complete the remaining assessment items and consider speaking with a qualified support person or counsellor if you are experiencing distress.",
  "automatic_contact_notification": false,
  "limitations": [
    "This safety policy is provisional and requires professional clinical review before real-world deployment.",
    "A negative or missing PHQ-9 item 9 response does not establish overall safety.",
    "ASQ suicide-screening questions remain disabled placeholders and are not fabricated or evaluated.",
    "Normalized questionnaire scores are not probabilities of danger or clinical risk.",
    "No automatic notifications are sent to emergency services, family members, teachers, or external services.",
    "Clustering results never override psychometric scoring or safety decisions."
  ],
  "safety_policy_version": "1.0.0-provisional"
}
`

**generate_recommendations Output:**
`json
{
  "status": "ok",
  "recommendation_engine_version": "1.0.0",
  "support_level": "undetermined",
  "routine_activities_suspended": false,
  "default_duration_used": true,
  "mandatory_safety_guidance": [
    {
      "recommendation_id": "REC_ASSESS_COMPLETE_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Complete Assessment & Check In with Human Support",
      "description": "Complete any unanswered questionnaire items so your profile is clearer, and consider checking in with a trusted person or campus support service if you feel distressed.",
      "ranking_score": 0.5533,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.0,
        "context_relevance": 0.3,
        "user_preferences": 0.5,
        "duration_compatibility": 0.8333
      },
      "duration_minutes": 10,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Triggered by incomplete safety or questionnaire information; completion and human check-in are encouraged.",
      "resource_id": "RES_ASSESSMENT_CHECKIN",
      "relevant_safety_limitations": [
        "Incomplete safety information does not establish that you are safe."
      ]
    }
  ],
  "recommendations": [
    {
      "recommendation_id": "REC_ASSESS_COMPLETE_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Complete Assessment & Check In with Human Support",
      "description": "Complete any unanswered questionnaire items so your profile is clearer, and consider checking in with a trusted person or campus support service if you feel distressed.",
      "ranking_score": 0.5533,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.0,
        "context_relevance": 0.3,
        "user_preferences": 0.5,
        "duration_compatibility": 0.8333
      },
      "duration_minutes": 10,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Triggered by incomplete safety or questionnaire information; completion and human check-in are encouraged.",
      "resource_id": "RES_ASSESSMENT_CHECKIN",
      "relevant_safety_limitations": [
        "Incomplete safety information does not establish that you are safe."
      ]
    },
    {
      "recommendation_id": "REC_COUNSEL_01",
      "rank": 2,
      "category": "Professional counselling and support",
      "title": "Professional Counselling & Student Support",
      "description": "Schedule a conversation with a licensed mental health professional or campus counselling service to discuss emotional well-being and support options.",
      "ranking_score": 0.415,
      "score_breakdown": {
        "safety_alignment": 0.7,
        "emotional_domain_relevance": 0.0,
        "context_relevance": 0.3,
        "user_preferences": 0.5,
        "duration_compatibility": 0.5
      },
      "duration_minutes": 30,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: aligned with undetermined profile.",
      "resource_id": "RES_COUNSELLING_GENERAL",
      "relevant_safety_limitations": [
        "Routine counselling appointments are not a substitute for urgent emergency assistance."
      ]
    },
    {
      "recommendation_id": "REC_READ_01",
      "rank": 3,
      "category": "Reading",
      "title": "Light Non-Academic Reading Break",
      "description": "Spend a few minutes reading light fiction, poetry, or an enjoyable topic unrelated to coursework.",
      "ranking_score": 0.4125,
      "score_breakdown": {
        "safety_alignment": 0.4,
        "emotional_domain_relevance": 0.0,
        "context_relevance": 0.65,
        "user_preferences": 0.5,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Selected as optional wellbeing support: aligned with undetermined profile.",
      "resource_id": "RES_READING_LIGHT",
      "relevant_safety_limitations": [
        "Optional leisure activity; not a clinical intervention."
      ]
    }
  ],
  "limitations": [
    "Recommendations are generated by a deterministic heuristic ranking system, not a trained ML effectiveness model.",
    "Ranking scores reflect rule-based relevance and must not be interpreted as treatment effectiveness percentages or clinical risk probabilities.",
    "All wellbeing activities are optional and non-diagnostic; they do not cure depression or anxiety.",
    "Unavailable or incomplete questionnaire domains remain unknown and are never treated as zero symptom scores.",
    "Safety assessment always takes precedence over routine activity ranking."
  ]
}
`

### Scenario 5: Explicit Urgent Safety Concern

**Inputs:**
`json
{
  "assessment_data": {
    "questionnaire_version": "v1",
    "responses": {
      "ANX_01": "Not at all",
      "ANX_02": "Not at all",
      "ANX_03": "Not at all",
      "ANX_04": "Not at all",
      "ANX_05": "Not at all",
      "ANX_06": "Not at all",
      "ANX_07": "Not at all",
      "DEP_01": "Not at all",
      "DEP_02": "Not at all",
      "DEP_03": "Not at all",
      "DEP_04": "Not at all",
      "DEP_05": "Not at all",
      "DEP_06": "Not at all",
      "DEP_07": "Not at all",
      "DEP_08": "Not at all",
      "DEP_09": "Not at all",
      "CTX_01": "Calm",
      "CTX_02": [
        "Academic workload"
      ],
      "CTX_03": "Slightly",
      "CTX_04": "Well supported",
      "PREF_01": [
        "Music",
        "Breathing exercises"
      ],
      "PREF_02": [
        "Lo-fi",
        "Instrumental"
      ],
      "PREF_03": "15"
    }
  },
  "safety_responses": {
    "immediate_danger_reported": true,
    "unable_to_stay_safe": false
  },
  "top_k": 3
}
`

**predict_emotional_profile Output:**
`json
{
  "status": "complete",
  "questionnaire_version": "v1",
  "profile_version": "1.0.0",
  "assessment_method": "psychometric_rule_based",
  "emotional_profile": {
    "stress": {
      "instrument": "PSS-10",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "anxiety": {
      "instrument": "GAD-7",
      "assessment_status": "complete",
      "raw_score": 0,
      "maximum_score": 21,
      "normalized_score": 0.0,
      "severity_band": "Minimal anxiety"
    },
    "depressive_symptoms": {
      "instrument": "PHQ-9",
      "assessment_status": "complete",
      "raw_score": 0,
      "maximum_score": 27,
      "normalized_score": 0.0,
      "severity_band": "Minimal depression"
    },
    "fatigue": {
      "instrument": "PROMIS Fatigue 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    },
    "sleep_disturbance": {
      "instrument": "PROMIS Sleep Disturbance 4a",
      "assessment_status": "unavailable",
      "raw_score": null,
      "maximum_score": null,
      "normalized_score": null,
      "severity_band": null
    }
  },
  "context": {
    "current_mood": "Calm",
    "stress_sources": [
      "Academic workload"
    ],
    "academic_functioning": "Slightly",
    "perceived_social_support": "Well supported"
  },
  "preferences": {
    "relaxation_activities": [
      "Music",
      "Breathing exercises"
    ],
    "music_preferences": [
      "Lo-fi",
      "Instrumental"
    ],
    "preferred_duration_minutes": "15"
  },
  "assessment_completeness": {
    "active_items_total": 23,
    "active_items_answered": 23,
    "active_items_substantive": 23,
    "active_items_declined": 0,
    "active_items_missing": 0,
    "declined_question_ids": [],
    "missing_question_ids": [],
    "instrument_statuses": {
      "PSS-10": "unavailable",
      "GAD-7": "complete",
      "PHQ-9": "complete",
      "PROMIS Fatigue 4a": "unavailable",
      "PROMIS Sleep Disturbance 4a": "unavailable"
    }
  },
  "safety_flags": {
    "dep_09_status": "negative",
    "requires_safety_follow_up": false,
    "overall_safety_determined": false,
    "safety_note": "A negative or missing PHQ-9 item 9 response does not establish overall safety; comprehensive safety screening (ASQ) remains disabled/unverified.",
    "asq_status": "disabled_placeholder",
    "automated_emergency_notifications": false
  },
  "limitations": [
    "This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system.",
    "Normalized scores represent relative instrument scores (raw_score / maximum_score * 100), not probabilities of mental illness or danger.",
    "Different instruments are not combined into an arbitrary overall mental health score.",
    "PSS-10, PROMIS Fatigue 4a, PROMIS Sleep Disturbance 4a, and ASQ candidate remain disabled placeholders.",
    "This engine does not provide medical diagnoses, treatment prescriptions, or automated emergency notifications.",
    "Contextual items and preferences do not infer clinical emotional conditions."
  ]
}
`

**ssess_safety Output:**
`json
{
  "assessment_status": "complete",
  "questionnaire_completeness": "complete",
  "support_level": "urgent_support",
  "safety_screening_status": "explicit_urgent_concern",
  "requires_safety_follow_up": true,
  "professional_support_recommended": true,
  "urgent_support_required": true,
  "overall_safety_determined": false,
  "reason_codes": [
    "EXPLICIT_IMMEDIATE_SAFETY_CONCERN"
  ],
  "user_facing_guidance": "Because you indicated immediate danger or difficulty staying safe, please seek urgent in-person human support right away: contact local emergency services, go to the nearest urgent care or crisis center, and reach out to a trusted person who can stay with you.",
  "automatic_contact_notification": false,
  "limitations": [
    "This safety policy is provisional and requires professional clinical review before real-world deployment.",
    "A negative or missing PHQ-9 item 9 response does not establish overall safety.",
    "ASQ suicide-screening questions remain disabled placeholders and are not fabricated or evaluated.",
    "Normalized questionnaire scores are not probabilities of danger or clinical risk.",
    "No automatic notifications are sent to emergency services, family members, teachers, or external services.",
    "Clustering results never override psychometric scoring or safety decisions."
  ],
  "safety_policy_version": "1.0.0-provisional"
}
`

**generate_recommendations Output:**
`json
{
  "status": "urgent_safety_override",
  "recommendation_engine_version": "1.0.0",
  "support_level": "urgent_support",
  "routine_activities_suspended": true,
  "default_duration_used": false,
  "mandatory_safety_guidance": [
    {
      "recommendation_id": "REC_URGENT_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Immediate Human Support & Emergency Guidance",
      "description": "Contact local emergency services, visit the nearest urgent care or crisis support center, and reach out to a trusted person who can stay with you right now.",
      "ranking_score": 0.6075,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 0.5,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Triggered by urgent safety assessment; immediate human support takes precedence over all routine activities.",
      "resource_id": "RES_URGENT_GUIDANCE",
      "relevant_safety_limitations": [
        "Urgent human-support guidance is not a substitute for professional clinical evaluation.",
        "No automatic emergency notifications are sent by this system."
      ]
    }
  ],
  "recommendations": [
    {
      "recommendation_id": "REC_URGENT_01",
      "rank": 1,
      "category": "Professional counselling and support",
      "title": "Immediate Human Support & Emergency Guidance",
      "description": "Contact local emergency services, visit the nearest urgent care or crisis support center, and reach out to a trusted person who can stay with you right now.",
      "ranking_score": 0.6075,
      "score_breakdown": {
        "safety_alignment": 1.0,
        "emotional_domain_relevance": 0.15,
        "context_relevance": 0.3,
        "user_preferences": 0.5,
        "duration_compatibility": 1.0
      },
      "duration_minutes": 15,
      "target_domains": [
        "anxiety",
        "depressive_symptoms"
      ],
      "reason": "Triggered by urgent safety assessment; immediate human support takes precedence over all routine activities.",
      "resource_id": "RES_URGENT_GUIDANCE",
      "relevant_safety_limitations": [
        "Urgent human-support guidance is not a substitute for professional clinical evaluation.",
        "No automatic emergency notifications are sent by this system."
      ]
    }
  ],
  "limitations": [
    "Recommendations are generated by a deterministic heuristic ranking system, not a trained ML effectiveness model.",
    "Ranking scores reflect rule-based relevance and must not be interpreted as treatment effectiveness percentages or clinical risk probabilities.",
    "All wellbeing activities are optional and non-diagnostic; they do not cure depression or anxiety.",
    "Unavailable or incomplete questionnaire domains remain unknown and are never treated as zero symptom scores.",
    "Safety assessment always takes precedence over routine activity ranking."
  ]
}
`
