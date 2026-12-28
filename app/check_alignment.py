
import sys
import joblib
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import required_features

MODEL_PATH = PROJECT_ROOT / "models"

preprocessor = joblib.load(
    MODEL_PATH / "feature_preprocessor.pkl"
)

selector = joblib.load(
    MODEL_PATH / "feature_selector.pkl"
)

training_features = list(preprocessor.feature_names_in_)
prediction_features = required_features

print("Training Feature Count:", len(training_features))
print("Prediction Feature Count:", len(prediction_features))

print("\nMissing Features:")
print(set(training_features) - set(prediction_features))

print("\nExtra Features:")
print(set(prediction_features) - set(training_features))

print("\nSame Feature Order:",
      training_features == prediction_features)

all_features = preprocessor.get_feature_names_out()
expected_selected = all_features[selector.get_support()]

saved_features = np.load(
    PROJECT_ROOT / "data/processed/selected_feature_names.npy",
    allow_pickle=True
)

print("\nSelected Feature Count:", len(expected_selected))
print("Saved Feature Count:", len(saved_features))

print("Selected Feature Order Matches:",
      np.array_equal(expected_selected, saved_features))
