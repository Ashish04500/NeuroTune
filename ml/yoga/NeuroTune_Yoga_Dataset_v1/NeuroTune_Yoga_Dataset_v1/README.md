# NeuroTune Yoga Dataset v1

## What is included
- `data/synthetic_assessment_profiles_500.csv`: 500 fictional test profiles, one row per profile. Raw response maps are JSON-encoded in a cell.
- `data/neurotune_yoga_dataset_v1.json`: full JSON bundle containing metadata, the original catalogue and all 500 synthetic profiles with extracted features and content-based recommendations.
- `data/yoga_catalogue.csv`: flattened copy of the real catalogue supplied in `yoga/yoga_catalog.json`.
- `data/yoga_catalog_source.json`: original catalogue structure copied without changing activity content.
- `data/synthetic_recommendation_candidates.csv`: one row per returned profile/activity recommendation, including rank and rule-based score.
- `scripts/feature_extraction.py`: feature extraction logic mirroring the uploaded current yoga recommendation engine.

## Provenance and important limitations
**The 500 profiles are 100% synthetic.** They are fictional algorithmically generated test fixtures, not real students, real assessments, observed preferences, or feedback. They must never be described as collected student data.

The catalogue is copied from the user-provided `yoga/yoga_catalog.json` (catalogue version `1.0.0`), with its activity text, tags, steps, modifications and precautions retained. The catalogue currently contains 10 activities ({'pose': 4, 'breathing': 2, 'session': 4}). It still carries `source_review_required`; qualified yoga-instructor review is required before real-world use.

The `relevance_score_rule_based` values and ranking are outputs of the existing explainable content-based ranking function. They are not probabilities, trained-model predictions, evidence of effectiveness, student preference labels, or clinical outcomes. Do not use these scores as ground-truth ML labels.

Safety screening is **not** synthesized or assessed here. For offline ranking generation only, the script supplied a self-care test fixture to the existing recommendation function. This is not a safety assessment and must never replace, weaken, or bypass production safety gates.

## Synthetic generation details
- Profiles: 500 (`SYN_YOGA_0001` to `SYN_YOGA_0500`)
- Random seed: `20261213` (reproducible)
- Questionnaire: active v1 questions/response labels from the provided frontend questionnaire; placeholder-only instruments are not generated as measurements.
- Response values are sampled from allowed options; they are not modeled as clinically realistic or statistically representative.
- Yoga preference distribution: 85% Yoga, 15% No preference, to exercise both recommendation and preference-gate paths.
- Recommendation status counts: `{'ok': 500}`

## Suggested use
1. Use the profiles to test feature extraction and recommendation API behavior.
2. Compare how focus tags, duration preferences and ranked activities change across profiles.
3. Use `synthetic_recommendation_candidates.csv` for pipeline and UI testing only.
4. Collect future feedback from consenting users through the existing feedback endpoint. Keep real feedback in a separate, access-controlled dataset and remove direct identifiers.
5. Only consider supervised or feedback-driven model training after enough genuine, appropriately collected feedback exists and labels/target definitions are justified. Compare any model against the current content-based baseline and preserve existing safety checks.

## CSV field notes
- `responses_json`: JSON object containing questionnaire response IDs and selected response values.
- `emotional_profile_json`: synthetic profile fields consumed by the current yoga feature extractor.
- `focus_tags`: derived by the current feature extraction rules; not manually assigned labels.
- `relevance_score_rule_based`: current heuristic score.
- `feedback_label` and `effectiveness_label`: intentionally blank; no real feedback or effectiveness labels exist.

## Validation
The archive was generated with 500 profile records, 3000 recommendation-candidate rows, and 10 catalogue entries. Verify counts by reading the CSV/JSON files before use.
