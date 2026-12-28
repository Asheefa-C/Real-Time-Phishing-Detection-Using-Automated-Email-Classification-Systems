
import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path("models")

preprocessor = joblib.load(
    MODEL_PATH / "feature_preprocessor.pkl"
)

selector = joblib.load(
    MODEL_PATH / "feature_selector.pkl"
)

random_forest = joblib.load(
    MODEL_PATH / "random_forest.pkl"
)

# Get transformed feature names
all_features = preprocessor.get_feature_names_out()

# Get selected feature names
selected_features = all_features[selector.get_support()]

# Random Forest importance
importance_df = pd.DataFrame({
    "Feature": selected_features,
    "Importance": random_forest.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 20 IMPORTANT FEATURES ==========")
print(importance_df.head(20).to_string(index=False))
