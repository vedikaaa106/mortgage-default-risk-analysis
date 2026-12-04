"""Reproducible Training, Validation, and Testing evaluation using the saved model pipeline."""

from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import ARTIFACTS_DIR, BASE_DIR


DATASET_CANDIDATES = [
    BASE_DIR / "backend" / "hmeq.csv",
    BASE_DIR / "data" / "hmeq.csv",
]


def find_hmeq_dataset_path() -> Optional[Path]:
    """Locate the HMEQ CSV file in the repository if available."""
    for path in DATASET_CANDIDATES:
        if path.exists():
            return path
    return None


def _score_split(
    model: Any,
    X_split: pd.DataFrame,
    y_split: pd.Series,
    threshold: float,
) -> Dict[str, Any]:
    probs = model.predict_proba(X_split)[:, 1]
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_split, preds, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_split)),
        "defaults": int((y_split == 1).sum()),
        "non_defaults": int((y_split == 0).sum()),
        "Accuracy": float(accuracy_score(y_split, preds)),
        "Precision": float(precision_score(y_split, preds, zero_division=0)),
        "Recall": float(recall_score(y_split, preds, zero_division=0)),
        "F1 Score": float(f1_score(y_split, preds, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_split, probs)),
        "Balanced Accuracy": float(balanced_accuracy_score(y_split, preds)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def compute_split_evaluations(metadata: Dict[str, Any]) -> Optional[Dict[str, Dict[str, Any]]]:
    """
    Reproduce the exact stratified 60/20/20 split (random_state=42) used during training
    and evaluate the saved Random Forest pipeline on Training, Validation, and Testing sets
    at the configured threshold (0.35).
    """
    dataset_path = find_hmeq_dataset_path()
    model_path = ARTIFACTS_DIR / "random_forest_model.joblib"
    if dataset_path is None or not model_path.exists():
        return None

    df = pd.read_csv(dataset_path)
    features = metadata.get("features", [])
    target = metadata.get("target", "BAD")
    threshold = float(metadata.get("selected_threshold", 0.35))
    random_state = int(metadata.get("random_state", 42))

    if target not in df.columns or not all(col in df.columns for col in features):
        return None

    X = df[features]
    y = df[target]

    # Exact stratified 60% train / 20% validation / 20% test split (matches test_metrics.json & imputer stats)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )

    model = joblib.load(model_path)

    return {
        "Training": _score_split(model, X_train, y_train, threshold),
        "Validation": _score_split(model, X_val, y_val, threshold),
        "Testing": _score_split(model, X_test, y_test, threshold),
    }
