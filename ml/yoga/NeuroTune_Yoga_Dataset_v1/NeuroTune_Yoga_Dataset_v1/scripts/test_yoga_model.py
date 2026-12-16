
import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / "yoga_relevance_model.joblib"

# Load trained model
saved = joblib.load(MODEL_PATH)
model = saved["model"]
feature_columns = saved["feature_columns"]

# Load synthetic recommendation candidates
df = pd.read_csv(
    DATA / "synthetic_recommendation_candidates.csv"
)

# Select one synthetic student
profile_id = df["profile_id"].iloc[0]
student = df[df["profile_id"] == profile_id].copy()

def parse_tags(value):
    if pd.isna(value):
        return set()
    return {
        tag.strip()
        for tag in str(value).split("|")
        if tag.strip()
    }

profile_tags = student["focus_tags"].apply(parse_tags)
activity_tags = student["activity_focus_tags"].apply(parse_tags)

all_tags = sorted(
    set().union(*profile_tags.tolist(), *activity_tags.tolist())
)

X = pd.DataFrame(index=student.index)

for tag in all_tags:
    X[f"profile_{tag}"] = profile_tags.apply(
        lambda tags: int(tag in tags)
    )
    X[f"activity_{tag}"] = activity_tags.apply(
        lambda tags: int(tag in tags)
    )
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

preferred = pd.to_numeric(
    student["preferred_duration_minutes"]
)
duration = pd.to_numeric(student["duration_minutes"])

X["preferred_duration"] = preferred
X["activity_duration"] = duration
X["duration_difference"] = (preferred - duration).abs()
X["duration_similarity"] = (
    1 - X["duration_difference"] / 30
).clip(lower=0)

X["yoga_selected"] = (
    student["yoga_selected"].astype(str).str.lower()
    .map({"true": 1, "false": 0}).fillna(0)
)

X["no_preference"] = (
    student["no_preference"].astype(str).str.lower()
    .map({"true": 1, "false": 0}).fillna(0)
)

kind_features = pd.get_dummies(
    student["kind"],
    prefix="kind",
    dtype=int
)

X = pd.concat([X, kind_features], axis=1)

# Ensure exactly the same training feature columns
X = X.reindex(columns=feature_columns, fill_value=0)

# Predict scores
student["predicted_score"] = model.predict(X)

student = student.sort_values(
    "predicted_score",
    ascending=False
)

print("\n===== NEUROTUNE ML PREDICTION DEMO =====")
print("Synthetic student:", profile_id)

print("\nPredicted yoga activity scores:\n")

print(
    student[
        [
            "activity_id",
            "kind",
            "predicted_score",
            "relevance_score_rule_based"
        ]
    ].to_string(index=False)
)

print("\nNOTE: Predictions imitate synthetic rule-based scores.")
