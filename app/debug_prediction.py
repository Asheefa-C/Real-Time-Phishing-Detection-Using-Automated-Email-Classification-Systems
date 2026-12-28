
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import extract_email_features, required_features

MODEL_PATH = PROJECT_ROOT / "models"

preprocessor = joblib.load(MODEL_PATH / "feature_preprocessor.pkl")
selector = joblib.load(MODEL_PATH / "feature_selector.pkl")
random_forest = joblib.load(MODEL_PATH / "random_forest.pkl")

email_text = """
From: security@paypal-account-check.example
To: customer@gmail.com
Reply-To: verify@unrelated-mail.example
Subject: URGENT - PayPal Account Suspended
Date: Sun, 27 Dec 2026 10:30:00 +0530
MIME-Version: 1.0
Content-Type: text/plain

Your PayPal account has been suspended due to suspicious activity.
Please verify your password and credit card details immediately.

Click here to restore your account:
https://paypal-account-check.example/verify
"""

# Extract features
features = extract_email_features(email_text)
email_df = pd.DataFrame([features]).reindex(columns=required_features)

# Preprocessing and feature selection
X_preprocessed = preprocessor.transform(email_df)
X_selected = selector.transform(X_preprocessed)

# Selected feature names
all_names = preprocessor.get_feature_names_out()
selected_names = all_names[selector.get_support()]

# Convert to normal array
if hasattr(X_selected, "toarray"):
    values = X_selected.toarray()[0]
else:
    values = np.asarray(X_selected)[0]

# Show feature values and importance
diagnostic = pd.DataFrame({
    "Feature": selected_names,
    "Value": values,
    "Importance": random_forest.feature_importances_
})

diagnostic = diagnostic.sort_values(
    "Importance", ascending=False
)

print("\n========== TOP 20 MODEL INPUT FEATURES ==========")
print(diagnostic.head(20).to_string(index=False))

# Prediction and probabilities
prediction = random_forest.predict(X_selected)[0]
probabilities = random_forest.predict_proba(X_selected)[0]

print("\nModel Classes:", random_forest.classes_)
print("Prediction:", prediction)
print("Probabilities:", dict(zip(random_forest.classes_, probabilities)))

# Individual tree votes
tree_predictions = np.array([
    tree.predict(X_selected)[0]
    for tree in random_forest.estimators_
])

print("\nLegitimate Tree Votes:", np.sum(tree_predictions == 0))
print("Phishing Tree Votes:", np.sum(tree_predictions == 1))
