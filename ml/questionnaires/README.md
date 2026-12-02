# NeuroTune Questionnaires Module (`ml/questionnaires`)

Modular, version-controlled questionnaire definitions, JSON Schema Draft 2020-12 validation, scoring configuration, and independent safety flag evaluation for NeuroTune (Phase 1).

> **Important Notice:** This module is a synthetic demonstration prototype pending clinical and ethical review. No automated emergency contact notifications are implemented, and emotional profile computation is deferred to Phase 2.

## Files

- `questionnaire_v1.json`: Single source of truth for all v1 questions and metadata (46 items total: 23 active, 23 disabled placeholders).
- `questionnaire_master.csv`: Generated from `questionnaire_v1.json` via `export_master_csv()`.
- `questionnaire_schema.json`: JSON Schema Draft 2020-12 specification.
- `scoring_config.json`: Instrument-level scoring rules, severity bands, reverse-scoring items, and reserved PROMIS placeholders.
- `loader.py`: Loaders for JSON, CSV, schema, scoring config, and CSV export.
- `validator.py`: Strict `jsonschema.Draft202012Validator` validation, response validation, single-instrument scoring, and independent safety flag evaluation.
- `references.md`: Scientific citations, official repository/publication URLs, permission evidence, verification dates, and verified vs. unverified status.
- `requirements.txt`: Module-local dependency file (`jsonschema>=4.26.0`) kept separate from the root `requirements.txt`.

## Dependencies

- Python 3.12+
- `jsonschema>=4.26.0` (declared in `ml/questionnaires/requirements.txt` and required by `validator.py` for Draft 2020-12 validation; root `requirements.txt` is unmodified during Phase 1).
- `pytest` (for running `tests/test_questionnaire.py`).

## Design Rules

1. **Missing responses are never zero:** Missing (`None`) items remain `"missing"`, and incomplete clinical instruments return `status="incomplete"` with `total_score=None`.
2. **Mutually exclusive options:** `"None"`, `"No preference"`, and `"Prefer not to answer"` cannot be combined with other selections in multi-select items.
3. **Clinical vs. non-clinical separation:** `CTX_*` and `PREF_*` items never contribute to clinical severity scores.
4. **Independent safety screening:** `DEP_09` (PHQ-9 item 9) is evaluated independently (`positive`, `negative`, or `undetermined` when missing).
5. **Disabled placeholders:** `PSS-10`, `PROMIS Fatigue 4a`, `PROMIS Sleep Disturbance 4a`, and `ASQ candidate` reject live responses unless `score_instrument(..., allow_disabled_synthetic=True)` is explicitly used for synthetic PSS-10 scoring tests.

## Running Tests

```bash
python -m pytest tests/test_questionnaire.py -v
```
