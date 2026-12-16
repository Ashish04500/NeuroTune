
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

profiles_path = DATA / "synthetic_assessment_profiles_500.csv"
candidates_path = DATA / "synthetic_recommendation_candidates.csv"
catalogue_path = DATA / "yoga_catalogue.csv"

# Load datasets
profiles = pd.read_csv(profiles_path)
candidates = pd.read_csv(candidates_path)
catalogue = pd.read_csv(catalogue_path)

print("\n========== NEUROTUNE EDA ==========")

# 1. Dataset overview
print("\n1. DATASET SHAPE")
print("Profiles:", profiles.shape)
print("Recommendation candidates:", candidates.shape)
print("Yoga catalogue:", catalogue.shape)

# 2. Missing values
print("\n2. MISSING VALUES")
print(profiles.isnull().sum())

# 3. Yoga preference distribution
print("\n3. YOGA PREFERENCE")
print(profiles["yoga_selected"].value_counts(dropna=False))

# 4. Preferred duration
print("\n4. PREFERRED DURATION")
print(profiles["preferred_duration_minutes"].value_counts().sort_index())

# 5. Focus tag distribution
print("\n5. FOCUS TAG DISTRIBUTION")
focus_tags = (
    profiles["focus_tags"]
    .fillna("")
    .str.split("|", regex=False)
    .explode()
    .str.strip()
)
print(focus_tags[focus_tags != ""].value_counts())

# 6. Recommendation activity distribution
print("\n6. RECOMMENDED ACTIVITIES")
print(candidates["activity_id"].value_counts())

# 7. Recommendation kind distribution
print("\n7. RECOMMENDATION TYPES")
print(candidates["kind"].value_counts())

# 8. Recommendation score summary
print("\n8. SCORE SUMMARY")
print(candidates["relevance_score_rule_based"].describe())

# 9. Visualizations
plt.figure(figsize=(8, 5))
profiles["yoga_selected"].value_counts().plot(kind="bar")
plt.title("Yoga Preference Distribution (Synthetic Profiles)")
plt.xlabel("Yoga Preference")
plt.ylabel("Number of Profiles")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
profiles["preferred_duration_minutes"].value_counts().sort_index().plot(kind="bar")
plt.title("Preferred Yoga Duration (Synthetic Profiles)")
plt.xlabel("Duration (minutes)")
plt.ylabel("Number of Profiles")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
candidates["activity_id"].value_counts().plot(kind="bar")
plt.title("Recommendation Activity Distribution (Synthetic Data)")
plt.xlabel("Activity ID")
plt.ylabel("Recommendation Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nEDA COMPLETED.")
print("Reminder: These results describe synthetic test data, not real students.")
