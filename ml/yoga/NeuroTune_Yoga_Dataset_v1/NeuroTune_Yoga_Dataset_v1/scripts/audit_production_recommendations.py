
import sys
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[3]

sys.path.insert(0, str(PROJECT_ROOT))

from ml.yoga.recommendation_engine import recommend_yoga

DATA = ROOT / "data"

profiles = pd.read_csv(
    DATA / "synthetic_assessment_profiles_500.csv"
)

candidates = pd.read_csv(
    DATA / "synthetic_recommendation_candidates.csv"
)

# Offline-only fixture for testing routine recommendation logic.
# This is NOT a real student's safety assessment.
test_safety = {
    "urgent_support_required": False,
    "requires_safety_follow_up": False,
    "support_level": "self_care"
}

test_recommendation_result = {
    "routine_activities_suspended": False
}

mismatches = []
status_errors = 0
score_errors = 0
profiles_tested = 0

print("\n===== PRODUCTION RECOMMENDATION AUDIT =====")

for _, row in profiles.iterrows():

    assessment_data = {
        "responses": json.loads(row["responses_json"])
    }

    emotional_profile = json.loads(
        row["emotional_profile_json"]
    )

    result = recommend_yoga(
        assessment_data=assessment_data,
        emotional_profile=emotional_profile,
        safety_assessment=test_safety,
        recommendation_result=test_recommendation_result,
        top_k=6
    )

    profiles_tested += 1

    expected = candidates[
        candidates["profile_id"] == row["profile_id"]
    ].sort_values("rank")

    if result["status"] != "ok":
        status_errors += 1
        mismatches.append(row["profile_id"])
        continue

    actual_recommendations = result["recommendations"]

    expected_ids = expected["activity_id"].tolist()
    actual_ids = [
        item["activity_id"]
        for item in actual_recommendations
    ]

    if expected_ids != actual_ids:
        mismatches.append(row["profile_id"])

    for actual, (_, expected_row) in zip(
        actual_recommendations,
        expected.iterrows()
    ):
        expected_score = float(
            expected_row["relevance_score_rule_based"]
        )

        actual_score = float(actual["relevance_score"])

        if abs(expected_score - actual_score) > 0.0001:
            score_errors += 1

print("\nPROFILES TESTED:", profiles_tested)
print("Recommendation status errors:", status_errors)
print("Profiles with recommendation mismatches:", len(set(mismatches)))
print("Individual score mismatches:", score_errors)

if not mismatches and not status_errors and not score_errors:
    print("\nSUCCESS: Production recommendations match the synthetic dataset.")
else:
    print("\nDIFFERENCES DETECTED.")
    print("First mismatched profile IDs:", mismatches[:10])

print(
    "\nNOTE: Routine safety approval above is an offline test fixture, "
    "not a real safety assessment."
)
