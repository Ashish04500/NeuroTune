
import sys
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[3]

sys.path.insert(0, str(PROJECT_ROOT))

from ml.yoga.recommendation_engine import (
    extract_features as production_extract
)

from feature_extraction import (
    extract_features as dataset_extract
)

profiles = pd.read_csv(
    ROOT / "data" / "synthetic_assessment_profiles_500.csv"
)

mismatches = []

for _, row in profiles.iterrows():
    assessment_data = {
        "responses": json.loads(row["responses_json"])
    }

    emotional_profile = json.loads(
        row["emotional_profile_json"]
    )

    production_features = production_extract(
        assessment_data, emotional_profile
    )

    dataset_features = dataset_extract(
        assessment_data, emotional_profile
    )

    if production_features != dataset_features:
        mismatches.append({
            "profile_id": row["profile_id"],
            "production": production_features,
            "dataset": dataset_features
        })

print("\n===== FEATURE PARITY AUDIT =====")
print("Profiles checked:", len(profiles))
print("Matching profiles:", len(profiles) - len(mismatches))
print("Mismatched profiles:", len(mismatches))

if mismatches:
    print("\nFirst mismatch:")
    print(mismatches[0])
else:
    print("\nSUCCESS: Both feature extraction implementations match.")
