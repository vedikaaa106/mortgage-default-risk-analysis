"""Configuration, theme tokens, historical dataset constants, and feature metadata."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"

DEFAULT_API_URL = "https://mortgage-default-risk-analysis.onrender.com"
API_URL = os.getenv("API_URL", DEFAULT_API_URL).rstrip("/")
API_DOCS_URL = f"{API_URL}/docs"

# Verified historical HMEQ dataset summary statistics
HISTORICAL_STATS = {
    "total_applications": 5960,
    "default_cases": 1189,
    "non_default_cases": 4771,
    "default_rate_pct": 19.95,
    "non_default_rate_pct": 80.05,
    "dataset_name": "HMEQ (Home Equity Loan Dataset)",
}

# Color palette: dark navy / charcoal + teal / electric blue accents
COLORS = {
    "bg": "#0b1120",
    "surface": "#131c31",
    "surface_alt": "#1a2540",
    "border": "rgba(148, 163, 184, 0.18)",
    "text": "#f1f5f9",
    "muted": "#94a3b8",
    "teal": "#14b8a6",
    "teal_light": "#2dd4bf",
    "blue": "#38bdf8",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "rose": "#f43f5e",
}

REASON_OPTIONS = ["Not provided", "HomeImp", "DebtCon"]
REASON_LABELS = {
    "Not provided": "Not provided (Model Imputes)",
    "HomeImp": "HomeImp — Home Improvement",
    "DebtCon": "DebtCon — Debt Consolidation",
}

JOB_OPTIONS = ["Not provided", "Other", "Office", "Mgr", "ProfExe", "Sales", "Self"]
JOB_LABELS = {
    "Not provided": "Not provided (Model Imputes)",
    "Other": "Other",
    "Office": "Office — Office / Clerical",
    "Mgr": "Mgr — Management",
    "ProfExe": "ProfExe — Professional / Executive",
    "Sales": "Sales",
    "Self": "Self — Self-Employed",
}

# Reference medians observed in the trained pipeline's SimpleImputer (used for borrower context)
TRAINING_MEDIANS = {
    "LOAN": 16200.0,
    "MORTDUE": 65948.5,
    "VALUE": 90000.0,
    "YOJ": 7.0,
    "DEROG": 0.0,
    "DELINQ": 0.0,
    "CLAGE": 173.19,
    "NINQ": 1.0,
    "CLNO": 20.0,
    "DEBTINC": 34.81,
}

FEATURE_DESCRIPTIONS = {
    "LOAN": "Requested loan amount ($)",
    "MORTDUE": "Amount due on existing mortgage ($)",
    "VALUE": "Current property value ($)",
    "REASON": "Loan purpose (HomeImp or DebtCon)",
    "JOB": "Borrower occupation category",
    "YOJ": "Years at present job",
    "DEROG": "Number of major derogatory reports",
    "DELINQ": "Number of delinquent credit lines",
    "CLAGE": "Age of oldest credit line (months)",
    "NINQ": "Number of recent credit inquiries",
    "CLNO": "Number of existing credit lines",
    "DEBTINC": "Debt-to-income ratio (%)",
}

# Presentation presets for live demonstration
BORROWER_PRESETS = {
    "Low-Risk Prime Applicant": {
        "LOAN": 18000.0,
        "MORTDUE": 68000.0,
        "VALUE": 115000.0,
        "REASON": "HomeImp",
        "JOB": "ProfExe",
        "YOJ": 9.0,
        "DEROG": 0.0,
        "DELINQ": 0.0,
        "CLAGE": 210.0,
        "NINQ": 0.0,
        "CLNO": 18.0,
        "DEBTINC": 28.5,
    },
    "Borderline Watchlist Applicant": {
        "LOAN": 22000.0,
        "MORTDUE": 75000.0,
        "VALUE": 92000.0,
        "REASON": "DebtCon",
        "JOB": "Other",
        "YOJ": 2.0,
        "DEROG": 1.0,
        "DELINQ": 1.0,
        "CLAGE": 95.0,
        "NINQ": 2.0,
        "CLNO": 22.0,
        "DEBTINC": 39.5,
    },
    "High-Risk Delinquent Applicant": {
        "LOAN": 25000.0,
        "MORTDUE": 82000.0,
        "VALUE": 90000.0,
        "REASON": "DebtCon",
        "JOB": "Sales",
        "YOJ": 1.0,
        "DEROG": 2.0,
        "DELINQ": 3.0,
        "CLAGE": 65.0,
        "NINQ": 4.0,
        "CLNO": 26.0,
        "DEBTINC": 46.5,
    },
}
