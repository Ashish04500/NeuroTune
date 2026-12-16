
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yoga_relevance_model.joblib"
OUTPUT_PATH = ROOT / "models" / "feature_importance.png"
CSV_PATH = ROOT / "models" / "feature_importance.csv"

# Load trained model
saved = joblib.load(MODEL_PATH)
model = saved["model"]
feature_names = saved["feature_columns"]

# Extract feature importance
importance = pd.DataFrame({
    "feature": feature_names,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance", ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.head(15).to_string(index=False))

# Save results
importance.to_csv(CSV_PATH, index=False)

# Plot top 15 features
top = importance.head(15).sort_values("importance")

plt.figure(figsize=(10, 7))
plt.barh(top["feature"], top["importance"])
plt.xlabel("Feature Importance")
plt.title("NeuroTune Yoga - Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=200)
plt.show()

print("\nSaved:", OUTPUT_PATH)
print("Saved:", CSV_PATH)
