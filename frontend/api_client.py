"""Resilient HTTP client for the deployed FastAPI backend with local artifact fallback."""

import json
from typing import Any, Dict, Optional, Tuple
import requests

from config import API_URL, ARTIFACTS_DIR


REQUEST_TIMEOUT_SECONDS = 50
HEALTH_TIMEOUT_SECONDS = 12


def _get_json(endpoint: str, timeout: int = HEALTH_TIMEOUT_SECONDS) -> Dict[str, Any]:
    url = f"{API_URL}{endpoint}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def check_api_health(timeout: int = HEALTH_TIMEOUT_SECONDS) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Check whether the FastAPI backend is reachable and the model is loaded."""
    try:
        data = _get_json("/health", timeout=timeout)
        if data.get("model_loaded"):
            return True, "Connected to deployed FastAPI prediction engine.", data
        return False, "API is reachable, but the ML model is not loaded.", data
    except requests.Timeout:
        return (
            False,
            "Connection timed out while waiting for the Render API (cold start may be in progress).",
            None,
        )
    except requests.ConnectionError:
        return (
            False,
            f"Unable to reach {API_URL}. Verify network connectivity or backend status.",
            None,
        )
    except requests.HTTPError as exc:
        return False, f"API health check returned HTTP {exc.response.status_code}.", None
    except requests.RequestException as exc:
        return False, f"Unexpected API error: {exc}", None


def load_local_json(filename: str) -> Optional[Dict[str, Any]]:
    """Read a JSON file from the local artifacts directory."""
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fetch_model_metadata(try_live: bool = True) -> Tuple[Dict[str, Any], str]:
    """
    Fetch model metadata from local artifacts enriched by live /model-info.
    Returns (metadata_dict, source_label).
    """
    local_meta = load_local_json("model_metadata.json") or {}
    if try_live:
        try:
            live_info = _get_json("/model-info", timeout=HEALTH_TIMEOUT_SECONDS)
            merged = {**local_meta, **live_info}
            return merged, "Live FastAPI (/model-info) + Local Metadata"
        except requests.RequestException:
            pass
    if local_meta:
        return local_meta, "Local Artifact Fallback (model_metadata.json)"
    raise RuntimeError("Neither live /model-info nor local model_metadata.json is available.")


def fetch_test_metrics(try_live: bool = True) -> Tuple[Dict[str, Any], str]:
    """
    Fetch model test-set evaluation metrics from /metrics, falling back to local JSON if API is offline.
    """
    if try_live:
        try:
            live_metrics = _get_json("/metrics", timeout=HEALTH_TIMEOUT_SECONDS)
            return live_metrics, "Live FastAPI (/metrics)"
        except requests.RequestException:
            pass
    local_metrics = load_local_json("test_metrics.json")
    if local_metrics:
        return local_metrics, "Local Artifact Fallback (test_metrics.json)"
    raise RuntimeError("Neither live /metrics nor local test_metrics.json is available.")


def predict_borrower_risk(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Send borrower features to POST /predict and return parsed response."""
    url = f"{API_URL}/predict"
    try:
        response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.Timeout as exc:
        raise RuntimeError(
            "Prediction request timed out. The Render backend may be waking up from sleep — please retry in a few seconds."
        ) from exc
    except requests.ConnectionError as exc:
        raise RuntimeError(
            f"Cannot connect to {API_URL}. Check internet access or backend availability."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error while contacting prediction API: {exc}") from exc

    if response.status_code == 422:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ValueError(f"Input validation rejected by API (HTTP 422): {detail}")

    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API error (HTTP {response.status_code}): {detail}")

    return response.json()


def load_model_feature_importances() -> Optional[Dict[str, float]]:
    """
    Extract aggregated feature importances from the local Random Forest pipeline artifact,
    if scikit-learn and joblib are available in the frontend environment.
    """
    model_path = ARTIFACTS_DIR / "random_forest_model.joblib"
    if not model_path.exists():
        return None
    try:
        import joblib

        pipeline = joblib.load(model_path)
        preprocessor = pipeline.named_steps.get("preprocessor")
        clf = pipeline.named_steps.get("model")
        if preprocessor is None or clf is None or not hasattr(clf, "feature_importances_"):
            return None

        raw_names = list(preprocessor.get_feature_names_out())
        importances = clf.feature_importances_

        aggregated: Dict[str, float] = {}
        for raw_name, imp in zip(raw_names, importances):
            clean = raw_name.split("__", 1)[-1]
            if clean.startswith("REASON_"):
                key = "REASON"
            elif clean.startswith("JOB_"):
                key = "JOB"
            else:
                key = clean
            aggregated[key] = aggregated.get(key, 0.0) + float(imp)

        return dict(sorted(aggregated.items(), key=lambda x: x[1], reverse=True))
    except Exception:
        return None
