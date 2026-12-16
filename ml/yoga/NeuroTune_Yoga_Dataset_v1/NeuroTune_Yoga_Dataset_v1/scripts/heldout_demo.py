
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

df = pd.read_csv(DATA / "synthetic_recommendation_candidates.csv")

saved = joblib.load(MODELS / "yoga_relevance_model.joblib")
model = saved["model"]
feature_columns = saved["feature_columns"]

def parse_tags(value):
    if pd.isna(value):
        return set()
    return {x.strip() for x in str(value).split("|") if x.strip()}

profile_tags = df["focus_tags"].apply(parse_tags)
activity_tags = df["activity_focus_tags"].apply(parse_tags)

all_tags = sorted(
    set().union(*profile_tags.tolist(), *activity_tags.tolist())
)

X = pd.DataFrame(index=df.index)

for tag in all_tags:
    X[f"profile_{tag}"] = profile_tags.apply(lambda x: int(tag in x))
    X[f"activity_{tag}"] = activity_tags.apply(lambda x: int(tag in x))
    X[f"overlap_{tag}"] = [
        int(tag in p and tag in a)
        for p, a in zip(profile_tags, activity_tags)
    ]

X["overlap_count"] = [
    len(p & a) for p, a in zip(profile_tags, activity_tags)
]
X["overlap_ratio"] = [
    len(p & a) / max(1, len(p))
    for p, a in zip(profile_tags, activity_tags)
]
X["profile_tag_count"] = profile_tags.apply(len)
X["activity_tag_count"] = activity_tags.apply(len)

preferred = pd.to_numeric(df["preferred_duration_minutes"])
duration = pd.to_numeric(df["duration_minutes"])

X["preferred_duration"] = preferred
X["activity_duration"] = duration
X["duration_difference"] = (preferred - duration).abs()
X["duration_similarity"] = (
    1 - X["duration_difference"] / 30
).clip(lower=0)

X["yoga_selected"] = (
    df["yoga_selected"].astype(str).str.lower()
    .map({"true": 1, "false": 0}).fillna(0)
)
X["no_preference"] = (
    df["no_preference"].astype(str).str.lower()
    .map({"true": 1, "false": 0}).fillna(0)
)

kind_features = pd.get_dummies(df["kind"], prefix="kind", dtype=int)
X = pd.concat([X, kind_features], axis=1)
X = X.reindex(columns=feature_columns, fill_value=0)

# Reproduce the original profile-level split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, df["relevance_score_rule_based"], groups=df["profile_id"])
)

test_profiles = df.iloc[test_idx]["profile_id"].unique()

# Choose a profile from the held-out test group
profile_id = test_profiles[0]

mask = df["profile_id"] == profile_id
student = df.loc[mask].copy()
student_X = X.loc[mask]

student["predicted_score"] = model.predict(student_X)

student = student.sort_values("predicted_score", ascending=False)

print("\n===== UNSEEN SYNTHETIC STUDENT DEMONSTRATION =====")
print("Student:", profile_id)
print("This profile was excluded from model training.")

print("\nPredicted versus original scores:\n")

print(student[
    [
        "activity_id",
        "kind",
        "predicted_score",
        "relevance_score_rule_based"
    ]
].to_string(index=False))

print("\nNOTE: Predictions imitate synthetic rule-based scores.")
