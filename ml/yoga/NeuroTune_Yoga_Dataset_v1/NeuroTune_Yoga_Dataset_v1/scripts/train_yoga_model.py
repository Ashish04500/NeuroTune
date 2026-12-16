
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA / "synthetic_recommendation_candidates.csv"

MODEL_PATH = MODEL_DIR / "yoga_relevance_model.joblib"
METRICS_PATH = MODEL_DIR / "training_metrics.json"

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATASET_PATH)

print("\n===== NEUROTUNE YOGA ML TRAINING =====")
print("Dataset records:", len(df))
print("Unique profiles:", df["profile_id"].nunique())

# Target: existing rule-based relevance score
TARGET = "relevance_score_rule_based"

required = [
    "profile_id",
    "focus_tags",
    "activity_focus_tags",
    "preferred_duration_minutes",
    "duration_minutes",
    "kind",
    "yoga_selected",
    "no_preference",
    TARGET
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df = df.dropna(subset=required).copy()

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def parse_tags(value):
    if pd.isna(value) or not str(value).strip():
        return set()
    return {
        tag.strip()
        for tag in str(value).split("|")
        if tag.strip()
    }

profile_tags = df["focus_tags"].apply(parse_tags)
activity_tags = df["activity_focus_tags"].apply(parse_tags)

all_tags = sorted(
    set().union(*profile_tags.tolist(), *activity_tags.tolist())
)

X = pd.DataFrame(index=df.index)

# Profile and activity tag features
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

# Matching features
overlap_counts = [
    len(p & a)
    for p, a in zip(profile_tags, activity_tags)
]

X["overlap_count"] = overlap_counts

X["overlap_ratio"] = [
    len(p & a) / max(1, len(p))
    for p, a in zip(profile_tags, activity_tags)
]

X["profile_tag_count"] = profile_tags.apply(len)
X["activity_tag_count"] = activity_tags.apply(len)

# Duration features
preferred = pd.to_numeric(
    df["preferred_duration_minutes"]
)

duration = pd.to_numeric(df["duration_minutes"])

X["preferred_duration"] = preferred
X["activity_duration"] = duration
X["duration_difference"] = (preferred - duration).abs()

X["duration_similarity"] = (
    1 - X["duration_difference"] / 30
).clip(lower=0)

# Preference features
X["yoga_selected"] = (
    df["yoga_selected"].astype(str).str.lower()
    .map({"true": 1, "false": 0}).fillna(0)
)

X["no_preference"] = (
    df["no_preference"].astype(str).str.lower()
    .map({"true": 1, "false": 0}).fillna(0)
)

# Activity type features
kind_features = pd.get_dummies(
    df["kind"],
    prefix="kind",
    dtype=int
)

X = pd.concat([X, kind_features], axis=1)

y = pd.to_numeric(df[TARGET])

groups = df["profile_id"]

# --------------------------------------------------
# PROFILE-LEVEL TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_profiles = set(groups.iloc[train_idx])
test_profiles = set(groups.iloc[test_idx])

assert train_profiles.isdisjoint(test_profiles)

print("\nTraining profiles:", len(train_profiles))
print("Testing profiles:", len(test_profiles))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Input features:", X.shape[1])

# --------------------------------------------------
# TRAIN RANDOM FOREST
# --------------------------------------------------

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

baseline_predictions = np.full(
    len(y_test),
    y_train.mean()
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

metrics = {
    "model": "RandomForestRegressor",
    "purpose": "Predict synthetic rule-based relevance scores",
    "dataset_type": "SYNTHETIC",
    "training_profiles": len(train_profiles),
    "testing_profiles": len(test_profiles),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "features": X.shape[1],
    "mae": round(float(mae), 6),
    "rmse": round(float(rmse), 6),
    "r2": round(float(r2), 6),
    "baseline_mae": round(float(baseline_mae), 6),
    "target": TARGET
}

# --------------------------------------------------
# SAVE MODEL AND REPORT
# --------------------------------------------------

joblib.dump(
    {
        "model": model,
        "feature_columns": X.columns.tolist(),
        "model_name": "NeuroTune Yoga Random Forest v1",
        "training_target": TARGET,
        "dataset_type": "SYNTHETIC"
    },
    MODEL_PATH
)

with METRICS_PATH.open("w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\n===== MODEL EVALUATION =====")
print("MAE:", round(mae, 6))
print("RMSE:", round(rmse, 6))
print("R2 Score:", round(r2, 6))
print("Baseline MAE:", round(baseline_mae, 6))

print("\n===== SAVED FILES =====")
print("Model:", MODEL_PATH)
print("Metrics:", METRICS_PATH)

print("\nIMPORTANT:")
print("This model learns synthetic rule-based relevance scores.")
print("It does not predict student satisfaction or yoga effectiveness.")

print("\nTRAINING COMPLETED.")
