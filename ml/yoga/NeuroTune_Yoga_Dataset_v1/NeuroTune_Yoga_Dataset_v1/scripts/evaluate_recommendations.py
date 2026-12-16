
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

file_path = DATA / "synthetic_recommendation_candidates.csv"
df = pd.read_csv(file_path)

print("\n===== NEUROTUNE RECOMMENDATION EVALUATION =====")

# 1. Recommendations per profile
counts = df.groupby("profile_id").size()

print("\n1. RECOMMENDATIONS PER PROFILE")
print(counts.value_counts().sort_index())

# 2. Check expected six recommendations
print("\n2. SIX RECOMMENDATIONS CHECK")
print("Profiles with exactly 6:", (counts == 6).sum())
print("Profiles without exactly 6:", (counts != 6).sum())

# 3. Duplicate activities
duplicates = df.duplicated(
    subset=["profile_id", "activity_id"]
)

print("\n3. DUPLICATE ACTIVITIES")
print("Duplicate rows:", duplicates.sum())

# 4. Rank validation
rank_errors = 0

for profile_id, group in df.groupby("profile_id"):
    ranks = sorted(group["rank"].tolist())
    if ranks != list(range(1, len(group) + 1)):
        rank_errors += 1

print("\n4. RANK VALIDATION")
print("Profiles with invalid ranks:", rank_errors)


# 5. Validate diversified ranking strategy
strategy_errors = 0
expected_kinds = {"session", "pose", "breathing"}

for profile_id, group in df.groupby("profile_id"):
    ordered = group.sort_values("rank").reset_index(drop=True)

    # First three recommendations should cover all three kinds
    first_three_kinds = set(ordered.head(3)["kind"])

    if first_three_kinds != expected_kinds:
        strategy_errors += 1
        continue

    # Remaining recommendations should be in descending score order
    remaining_scores = ordered.iloc[3:]["relevance_score_rule_based"].tolist()

    if any(
        remaining_scores[i] < remaining_scores[i + 1]
        for i in range(len(remaining_scores) - 1)
    ):
        strategy_errors += 1

print("\n5. DIVERSIFIED RANKING VALIDATION")
print("Profiles with strategy violations:", strategy_errors)
print("Profiles following strategy:", 500 - strategy_errors)


# 6. Activity types
print("\n6. ACTIVITY TYPE DISTRIBUTION")
print(df["kind"].value_counts())

# 7. Synthetic data verification
print("\n7. SYNTHETIC DATA CHECK")
print(df["synthetic_data"].value_counts(dropna=False))
# 8. Inspect profiles with score-order violations
print("\n8. RANKING DIAGNOSTIC")

violation_count = 0

for profile_id, group in df.groupby("profile_id"):
    ordered = group.sort_values("rank")

    scores = ordered["relevance_score_rule_based"].tolist()

    if any(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
        violation_count += 1

        if violation_count <= 3:
            print(f"\nProfile: {profile_id}")
            print(
                ordered[
                    [
                        "rank",
                        "activity_id",
                        "kind",
                        "relevance_score_rule_based"
                    ]
                ].to_string(index=False)
            )

print("\nEVALUATION COMPLETED.")
print("These checks evaluate synthetic test outputs, not real-world effectiveness.")
