
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys
from pathlib import Path

# ==========================================
# PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ==========================================
# IMPORT PREDICTION FUNCTION
# ==========================================

from src.predict import predict_email

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Real-Time Phishing Detection API",
    description="API for detecting phishing and legitimate emails using Random Forest",
    version="2.0"
)

# ==========================================
# EMAIL REQUEST MODEL
# ==========================================

class EmailRequest(BaseModel):
    email_text: str = Field(
        ...,
        min_length=1,
        description="Complete email content including headers and body"
    )

# ==========================================
# HOME API
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Phishing Detection API is running successfully!",
        "model": "Random Forest",
        "features": 29
    }

# ==========================================
# PREDICTION API
# ==========================================

@app.post("/predict")
def predict(request: EmailRequest):

    try:
        result = predict_email(request.email_text)

        return {
            "status": "success",
            "prediction": result["prediction"],
            "legitimate_probability": result["legitimate_probability"],
            "phishing_probability": result["phishing_probability"]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
