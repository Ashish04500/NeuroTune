
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[3]

production_path = PROJECT_ROOT / "ml" / "yoga" / "yoga_catalog.json"
dataset_path = ROOT / "data" / "yoga_catalog_source.json"

with production_path.open("r", encoding="utf-8") as f:
    production_catalog = json.load(f)

with dataset_path.open("r", encoding="utf-8") as f:
    dataset_catalog = json.load(f)

production_activities = {
    item["activity_id"]: item
    for item in production_catalog["activities"]
}

dataset_activities = {
    item["activity_id"]: item
    for item in dataset_catalog["activities"]
}

print("\n===== YOGA CATALOGUE PARITY AUDIT =====")

print("Production activities:", len(production_activities))
print("Dataset activities:", len(dataset_activities))

missing_in_dataset = (
    set(production_activities) - set(dataset_activities)
)

missing_in_production = (
    set(dataset_activities) - set(production_activities)
)

print("\nMissing in dataset:", missing_in_dataset)
print("Missing in production:", missing_in_production)

field_mismatches = []

for activity_id in (
    set(production_activities) & set(dataset_activities)
):
    production_item = production_activities[activity_id]
    dataset_item = dataset_activities[activity_id]

    if production_item != dataset_item:
        differences = [
            key for key in set(production_item) | set(dataset_item)
            if production_item.get(key) != dataset_item.get(key)
        ]

        field_mismatches.append({
            "activity_id": activity_id,
            "different_fields": sorted(differences)
        })

print("\nActivities with field mismatches:", len(field_mismatches))

for mismatch in field_mismatches:
    print(mismatch)

if not missing_in_dataset and not missing_in_production and not field_mismatches:
    print("\nSUCCESS: Production and dataset catalogues match exactly.")
else:
    print("\nWARNING: Catalogue differences detected.")
