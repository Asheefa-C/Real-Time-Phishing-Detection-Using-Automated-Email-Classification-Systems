
import joblib
from pathlib import Path

model_path = Path("models")

files = [
    "feature_preprocessor.pkl",
    "feature_selection_preprocessor.pkl",
    "preprocessor.pkl",
    "feature_selector.pkl",
    "random_forest.pkl"
]

for filename in files:
    path = model_path / filename

    print("\n==============================")
    print("File:", filename)

    try:
        model = joblib.load(path)

        print("Type:", type(model).__name__)
        print("Input Features:", getattr(model, "n_features_in_", "Not available"))

        if hasattr(model, "get_support"):
            print("Selected Features:", model.get_support().sum())

    except Exception as e:
        print("Error:", e)
