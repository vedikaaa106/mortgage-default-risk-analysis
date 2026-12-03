
from pathlib import Path
import json
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from .schemas import BorrowerInput


BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "random_forest_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
METRICS_PATH = ARTIFACTS_DIR / "test_metrics.json"

# Load saved model and supporting files
model = joblib.load(MODEL_PATH)

with open(METADATA_PATH) as f:
    metadata = json.load(f)

with open(METRICS_PATH) as f:
    metrics = json.load(f)

THRESHOLD = metadata["selected_threshold"]
FEATURES = metadata["features"]

app = FastAPI(
    title="Mortgage Default Risk API",
    description="API for predicting mortgage default probability.",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Mortgage Default Risk API",
        "documentation": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.get("/model-info")
def model_info():
    return {
        "project": metadata["project"],
        "model_name": metadata["model_name"],
        "target": metadata["target"],
        "selected_threshold": THRESHOLD,
        "features": FEATURES
    }


@app.get("/metrics")
def get_metrics():
    return metrics


@app.post("/predict")
def predict(borrower: BorrowerInput):
    try:
        input_data = borrower.model_dump()

        # Preserve the exact training feature order
        input_df = pd.DataFrame([input_data], columns=FEATURES)

        probabilities = model.predict_proba(input_df)[0]

        default_probability = float(probabilities[1])
        non_default_probability = float(probabilities[0])

        prediction = int(default_probability >= THRESHOLD)

        return {
            "prediction": prediction,
            "prediction_label": (
                "Default" if prediction == 1 else "Non-Default"
            ),
            "default_probability": round(default_probability, 4),
            "non_default_probability": round(non_default_probability, 4),
            "threshold": THRESHOLD,
            "model": metadata["model_name"],
            "disclaimer": "This prediction is a model estimate, not a lending decision."
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
