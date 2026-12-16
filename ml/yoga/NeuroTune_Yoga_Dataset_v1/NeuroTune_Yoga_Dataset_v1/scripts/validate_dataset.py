
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

profiles_file = DATA / "synthetic_assessment_profiles_500.csv"
candidates_file = DATA / "synthetic_recommendation_candidates.csv"
catalogue_file = DATA / "yoga_catalogue.csv"
json_file = DATA / "neurotune_yoga_dataset_v1.json"

def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

profiles = read_csv(profiles_file)
candidates = read_csv(candidates_file)
catalogue = read_csv(catalogue_file)

with json_file.open("r", encoding="utf-8") as f:
    dataset = json.load(f)

profile_ids = [p["profile_id"] for p in profiles]

checks = {
    "Exactly 500 profiles": len(profiles) == 500,
    "Unique profile IDs": len(profile_ids) == len(set(profile_ids)),
    "All profiles marked synthetic": all(
        p["synthetic_data"].lower() == "true" for p in profiles
    ),
    "All profiles have synthetic notice": all(
        "SYNTHETIC" in p["data_notice"].upper() for p in profiles
    ),
    "10 catalogue activities": len(catalogue) == 10,
    "JSON contains 500 profiles": len(dataset["profiles"]) == 500,
    "Feedback labels are blank": all(
        not row["feedback_label"] and not row["effectiveness_label"]
        for row in candidates
    ),
    "No missing profile IDs": all(profile_ids),
}

print("\nNEUROTUNE DATASET VALIDATION\n")

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'} - {name}")

print("\nRECORD COUNTS")
print("Profiles:", len(profiles))
print("Recommendation candidates:", len(candidates))
print("Catalogue activities:", len(catalogue))

if all(checks.values()):
    print("\nSUCCESS: Basic dataset validation passed.")
else:
    print("\nWARNING: Some checks failed. Review before proceeding.")
