
import joblib
from pathlib import Path

preprocessor = joblib.load(
    Path("models") / "feature_preprocessor.pkl"
)

print("========== PREPROCESSOR DETAILS ==========")

for name, transformer, columns in preprocessor.transformers_:

    print("\nTransformer:", name)
    print("Columns:", columns)

    if hasattr(transformer, "named_steps"):
        for step_name, step in transformer.named_steps.items():

            print("Step:", step_name)

            if hasattr(step, "statistics_"):
                print("Imputation Statistics:")

                for col, value in zip(
                    columns,
                    step.statistics_
                ):
                    print(f"{col}: {value}")
