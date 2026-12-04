"""Mortgage Default Risk Analysis — Executive Risk Analytics & Scoring Dashboard."""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from config import (
    API_DOCS_URL,
    API_URL,
    BORROWER_PRESETS,
    COLORS,
    DATA_DIR,
    FEATURE_DESCRIPTIONS,
    HISTORICAL_STATS,
    JOB_LABELS,
    JOB_OPTIONS,
    REASON_LABELS,
    REASON_OPTIONS,
    TRAINING_MEDIANS,
)
from api_client import (
    check_api_health,
    fetch_model_metadata,
    fetch_test_metrics,
    load_model_feature_importances,
    predict_borrower_risk,
)
from charts import (
    build_class_distribution_chart,
    build_confusion_matrices_chart,
    build_dataset_split_chart,
    build_feature_importance_chart,
    build_metrics_bar_chart,
    build_microdata_charts,
    build_probability_comparison_bar,
    build_probability_gauge,
    build_split_comparison_chart,
)
from evaluation import compute_split_evaluations, find_hmeq_dataset_path


st.set_page_config(
    page_title="Mortgage Default Risk Analysis",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------
# STYLING
# ------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: radial-gradient(circle at top right, #111d35 0%, {COLORS['bg']} 55%);
                color: {COLORS['text']};
            }}
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 3rem;
                max-width: 1320px;
            }}
            [data-testid="stSidebar"] {{
                background-color: #0e1628;
                border-right: 1px solid {COLORS['border']};
            }}
            .hero-banner {{
                background: linear-gradient(135deg, #0f203c 0%, #11304b 60%, #0f3d4c 100%);
                border: 1px solid rgba(45, 212, 191, 0.25);
                border-radius: 16px;
                padding: 1.75rem 2rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
            }}
            .hero-eyebrow {{
                color: {COLORS['teal_light']};
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                margin-bottom: 0.35rem;
            }}
            .hero-title {{
                color: #ffffff;
                font-size: 2rem;
                font-weight: 750;
                margin: 0 0 0.4rem 0;
                line-height: 1.2;
            }}
            .hero-subtitle {{
                color: #cbd5e1;
                font-size: 0.98rem;
                margin: 0;
            }}
            .section-header {{
                display: flex;
                align-items: baseline;
                justify-content: space-between;
                border-bottom: 1px solid {COLORS['border']};
                padding-bottom: 0.5rem;
                margin: 2rem 0 1rem 0;
            }}
            .section-title {{
                font-size: 1.28rem;
                font-weight: 700;
                color: {COLORS['text']};
                margin: 0;
            }}
            .section-badge {{
                font-size: 0.74rem;
                font-weight: 600;
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                background: rgba(20, 184, 166, 0.14);
                color: {COLORS['teal_light']};
                border: 1px solid rgba(45, 212, 191, 0.3);
            }}
            .section-badge-blue {{
                background: rgba(56, 189, 248, 0.14);
                color: {COLORS['blue']};
                border: 1px solid rgba(56, 189, 248, 0.3);
            }}
            .kpi-card {{
                background: linear-gradient(180deg, {COLORS['surface_alt']} 0%, {COLORS['surface']} 100%);
                border: 1px solid {COLORS['border']};
                border-top: 3px solid {COLORS['teal']};
                border-radius: 12px;
                padding: 1.1rem 1.2rem;
                height: 100%;
            }}
            .kpi-card-rose {{
                border-top-color: {COLORS['rose']};
            }}
            .kpi-card-emerald {{
                border-top-color: {COLORS['emerald']};
            }}
            .kpi-card-blue {{
                border-top-color: {COLORS['blue']};
            }}
            .kpi-card-amber {{
                border-top-color: {COLORS['amber']};
            }}
            .kpi-label {{
                color: {COLORS['muted']};
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                margin-bottom: 0.35rem;
            }}
            .kpi-value {{
                color: #ffffff;
                font-size: 1.85rem;
                font-weight: 750;
                line-height: 1.15;
                margin-bottom: 0.3rem;
            }}
            .kpi-sub {{
                color: {COLORS['muted']};
                font-size: 0.8rem;
            }}
            .status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.35rem 0.75rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 600;
            }}
            .status-online {{
                background: rgba(16, 185, 129, 0.14);
                color: #34d399;
                border: 1px solid rgba(16, 185, 129, 0.35);
            }}
            .status-offline {{
                background: rgba(244, 63, 94, 0.14);
                color: #fb7185;
                border: 1px solid rgba(244, 63, 94, 0.35);
            }}
            .info-panel {{
                background: {COLORS['surface']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px;
                padding: 1.1rem 1.25rem;
            }}
            .result-banner-default {{
                background: rgba(244, 63, 94, 0.13);
                border: 1px solid rgba(244, 63, 94, 0.4);
                border-left: 5px solid {COLORS['rose']};
                border-radius: 12px;
                padding: 1.1rem 1.3rem;
            }}
            .result-banner-safe {{
                background: rgba(16, 185, 129, 0.13);
                border: 1px solid rgba(16, 185, 129, 0.4);
                border-left: 5px solid {COLORS['emerald']};
                border-radius: 12px;
                padding: 1.1rem 1.3rem;
            }}
            .meta-table-row {{
                display: flex;
                justify-content: space-between;
                padding: 0.52rem 0;
                border-bottom: 1px solid {COLORS['border']};
                font-size: 0.9rem;
            }}
            .meta-table-row:last-child {{
                border-bottom: none;
            }}
            .meta-key {{
                color: {COLORS['muted']};
                font-weight: 500;
            }}
            .meta-val {{
                color: {COLORS['text']};
                font-weight: 600;
                text-align: right;
            }}
            .eval-card {{
                background: {COLORS['surface']};
                border: 1px solid {COLORS['border']};
                border-radius: 12px;
                padding: 1rem 1.15rem;
                height: 100%;
            }}
            .eval-card-title {{
                font-size: 1rem;
                font-weight: 700;
                color: {COLORS['text']};
                margin-bottom: 0.15rem;
            }}
            .eval-card-sub {{
                font-size: 0.78rem;
                color: {COLORS['muted']};
                margin-bottom: 0.75rem;
            }}
            .eval-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 0.88rem;
            }}
            .eval-table th {{
                text-align: left;
                color: {COLORS['muted']};
                font-weight: 600;
                font-size: 0.76rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                padding: 0.5rem 0.65rem;
                border-bottom: 1px solid {COLORS['border']};
            }}
            .eval-table td {{
                padding: 0.48rem 0.65rem;
                border-bottom: 1px solid rgba(148, 163, 184, 0.1);
                color: {COLORS['text']};
            }}
            .eval-table tr:last-child td {{
                border-bottom: none;
            }}
            .eval-num {{
                text-align: right;
                font-variant-numeric: tabular-nums;
                font-weight: 600;
            }}
            .cm-mini {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 0.75rem;
                font-size: 0.82rem;
                text-align: center;
            }}
            .cm-mini th {{
                color: {COLORS['muted']};
                font-weight: 600;
                padding: 0.35rem;
                font-size: 0.73rem;
            }}
            .cm-mini td {{
                padding: 0.48rem 0.35rem;
                border-radius: 6px;
                border: 2px solid {COLORS['surface']};
                font-weight: 700;
            }}
            .cm-good {{
                background: rgba(20, 184, 166, 0.18);
                color: #5eead4;
            }}
            .cm-bad {{
                background: rgba(244, 63, 94, 0.16);
                color: #fda4af;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, badge_text: str, blue_badge: bool = False) -> None:
    badge_cls = "section-badge section-badge-blue" if blue_badge else "section-badge"
    st.markdown(
        f"""
        <div class="section-header">
            <h2 class="section-title">{title}</h2>
            <span class="{badge_cls}">{badge_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, variant: str = "teal") -> None:
    variant_cls = "" if variant == "teal" else f" kpi-card-{variant}"
    st.markdown(
        f"""
        <div class="kpi-card{variant_cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# CACHED LOADERS
# ------------------------------------------------------------------
@st.cache_data(ttl=90, show_spinner=False)
def get_cached_health() -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    return check_api_health()


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_metadata(try_live: bool = True) -> Tuple[Dict[str, Any], str]:
    return fetch_model_metadata(try_live=try_live)


@st.cache_data(ttl=300, show_spinner=False)
def get_cached_metrics(try_live: bool = True) -> Tuple[Dict[str, Any], str]:
    return fetch_test_metrics(try_live=try_live)


@st.cache_data(show_spinner=False)
def get_cached_feature_importances() -> Optional[Dict[str, float]]:
    return load_model_feature_importances()


@st.cache_data(show_spinner=False)
def load_optional_hmeq_dataset() -> Optional[pd.DataFrame]:
    """Load the HMEQ CSV from repository backend/ or data/ directory if available."""
    dataset_path = find_hmeq_dataset_path()
    if dataset_path is not None:
        try:
            df = pd.read_csv(dataset_path)
            if "BAD" in df.columns and "LOAN" in df.columns:
                return df
        except Exception:
            pass
    if DATA_DIR.exists():
        for candidate in sorted(DATA_DIR.glob("*.csv")):
            try:
                df = pd.read_csv(candidate)
                if "BAD" in df.columns and "LOAN" in df.columns:
                    return df
            except Exception:
                continue
    return None


@st.cache_data(show_spinner=False)
def get_cached_split_evaluations(
    features: Tuple[str, ...],
    target: str,
    threshold: float,
    random_state: int,
) -> Optional[Dict[str, Dict[str, Any]]]:
    return compute_split_evaluations(
        {
            "features": list(features),
            "target": target,
            "selected_threshold": threshold,
            "random_state": random_state,
        }
    )


def render_split_performance_card(title: str, subtitle: str, stats: Dict[str, Any], accent: str) -> None:
    """Render an HTML performance & confusion-matrix card for a single dataset split."""
    metric_order = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Balanced Accuracy",
    ]
    rows_html = "".join(
        f"<tr><td>{m}</td><td class='eval-num'>{stats[m] * 100:.2f}%</td></tr>"
        for m in metric_order
    )
    st.markdown(
        f"""
        <div class="eval-card" style="border-top: 3px solid {accent};">
            <div class="eval-card-title">{title}</div>
            <div class="eval-card-sub">{subtitle} · n = {stats['n']:,} ({stats['defaults']:,} Defaults)</div>
            <table class="eval-table">
                <thead><tr><th>Metric</th><th style="text-align:right;">Score</th></tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
            <table class="cm-mini">
                <thead>
                    <tr><th></th><th>Pred: Non-Def (0)</th><th>Pred: Default (1)</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <th style="text-align:left;">Actual 0</th>
                        <td class="cm-good">TN: {stats['TN']:,}</td>
                        <td class="cm-bad">FP: {stats['FP']:,}</td>
                    </tr>
                    <tr>
                        <th style="text-align:left;">Actual 1</th>
                        <td class="cm-bad">FN: {stats['FN']:,}</td>
                        <td class="cm-good">TP: {stats['TP']:,}</td>
                    </tr>
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_split_comparison_table(split_evals: Dict[str, Dict[str, Any]]) -> None:
    """Render combined Training vs Validation vs Testing comparison table."""
    tr = split_evals["Training"]
    va = split_evals["Validation"]
    te = split_evals["Testing"]
    metric_order = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Balanced Accuracy",
    ]
    rows_html = ""
    for m in metric_order:
        gap = (tr[m] - te[m]) * 100
        rows_html += (
            f"<tr>"
            f"<td><strong>{m}</strong></td>"
            f"<td class='eval-num'>{tr[m] * 100:.2f}%</td>"
            f"<td class='eval-num'>{va[m] * 100:.2f}%</td>"
            f"<td class='eval-num'>{te[m] * 100:.2f}%</td>"
            f"<td class='eval-num' style='color:{COLORS['amber']};'>+{gap:.2f} pp</td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <div class="eval-card">
            <table class="eval-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th style="text-align:right;">Training (n={tr['n']:,})</th>
                        <th style="text-align:right;">Validation (n={va['n']:,})</th>
                        <th style="text-align:right;">Testing (n={te['n']:,})</th>
                        <th style="text-align:right;">Train–Test Gap</th>
                    </tr>
                </thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# FORM STATE & EXPLANATION HELPERS
# ------------------------------------------------------------------
INPUT_KEYS = [
    "LOAN", "MORTDUE", "VALUE", "REASON", "JOB", "YOJ",
    "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC",
]


def init_form_state() -> None:
    defaults = BORROWER_PRESETS["Low-Risk Prime Applicant"]
    for key in INPUT_KEYS:
        widget_key = f"input_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = defaults[key]


def apply_preset(preset_values: Optional[Dict[str, Any]]) -> None:
    for key in INPUT_KEYS:
        widget_key = f"input_{key}"
        if preset_values is None:
            st.session_state[widget_key] = "Not provided" if key in ("REASON", "JOB") else None
        else:
            st.session_state[widget_key] = preset_values[key]


def get_filter_bounds(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute default filter options and numeric slider bounds from the HMEQ dataset."""
    reason_opts = sorted(df["REASON"].dropna().unique().tolist()) + ["Missing"]
    job_opts = sorted(df["JOB"].dropna().unique().tolist()) + ["Missing"]
    loan_min, loan_max = int(df["LOAN"].min()), int(df["LOAN"].max())
    debt_min = float(int(df["DEBTINC"].min() * 2) / 2)
    debt_max = float(int(df["DEBTINC"].max() * 2 + 1) / 2)
    yoj_min, yoj_max = float(df["YOJ"].min()), float(df["YOJ"].max())
    delinq_min, delinq_max = int(df["DELINQ"].min()), int(df["DELINQ"].max())
    return {
        "reason_opts": reason_opts,
        "job_opts": job_opts,
        "loan_bounds": (loan_min, loan_max),
        "debt_bounds": (debt_min, debt_max),
        "yoj_bounds": (yoj_min, yoj_max),
        "delinq_bounds": (delinq_min, delinq_max),
    }


def init_portfolio_filters(bounds: Dict[str, Any]) -> None:
    defaults = {
        "flt_reason": bounds["reason_opts"],
        "flt_job": bounds["job_opts"],
        "flt_loan": bounds["loan_bounds"],
        "flt_debtinc": bounds["debt_bounds"],
        "flt_yoj": bounds["yoj_bounds"],
        "flt_delinq": bounds["delinq_bounds"],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_portfolio_filters(bounds: Dict[str, Any]) -> None:
    st.session_state["flt_reason"] = list(bounds["reason_opts"])
    st.session_state["flt_job"] = list(bounds["job_opts"])
    st.session_state["flt_loan"] = bounds["loan_bounds"]
    st.session_state["flt_debtinc"] = bounds["debt_bounds"]
    st.session_state["flt_yoj"] = bounds["yoj_bounds"]
    st.session_state["flt_delinq"] = bounds["delinq_bounds"]


def apply_portfolio_filters(df: pd.DataFrame, bounds: Dict[str, Any]) -> pd.DataFrame:
    """Filter HMEQ dataframe while preserving missing values unless narrowed on that dimension."""
    mask = pd.Series(True, index=df.index)

    sel_reason = st.session_state.get("flt_reason", bounds["reason_opts"])
    reason_series = df["REASON"].fillna("Missing")
    mask &= reason_series.isin(sel_reason)

    sel_job = st.session_state.get("flt_job", bounds["job_opts"])
    job_series = df["JOB"].fillna("Missing")
    mask &= job_series.isin(sel_job)

    for col, state_key, (b_min, b_max) in [
        ("LOAN", "flt_loan", bounds["loan_bounds"]),
        ("DEBTINC", "flt_debtinc", bounds["debt_bounds"]),
        ("YOJ", "flt_yoj", bounds["yoj_bounds"]),
        ("DELINQ", "flt_delinq", bounds["delinq_bounds"]),
    ]:
        lo, hi = st.session_state.get(state_key, (b_min, b_max))
        if lo > b_min or hi < b_max:
            mask &= df[col].between(lo, hi)

    return df.loc[mask].copy()


def validate_borrower_inputs(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not any(v is not None for v in payload.values()):
        errors.append("Please provide at least one borrower feature before requesting a prediction.")
        return errors

    if payload["LOAN"] is not None and payload["LOAN"] <= 0:
        errors.append("Loan Amount (LOAN) must be greater than 0.")
    for field in ("MORTDUE", "VALUE", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"):
        val = payload[field]
        if val is not None and val < 0:
            errors.append(f"{field} cannot be negative.")
    if payload["DEBTINC"] is not None and payload["DEBTINC"] > 200:
        errors.append("Debt-to-Income Ratio (DEBTINC) appears out of realistic bounds (> 200%).")
    return errors


def build_plain_language_explanation(
    payload: Dict[str, Any],
    result: Dict[str, Any],
) -> Tuple[str, List[str]]:
    prob = result["default_probability"]
    threshold = result["threshold"]
    label = result["prediction_label"]

    if prob >= threshold:
        summary = (
            f"The model estimates a **{prob * 100:.2f}%** probability of default, which meets or exceeds "
            f"the bank's **{threshold * 100:.0f}%** decision threshold. Consequently, the application is "
            f"classified as **{label}** and flagged for elevated credit review or risk mitigation."
        )
    elif prob >= 0.20:
        summary = (
            f"The model estimates a **{prob * 100:.2f}%** probability of default. Although this remains below "
            f"the **{threshold * 100:.0f}%** decision threshold (classified as **{label}**), it sits in a "
            f"moderate watchlist band where credit officers typically verify income and collateral."
        )
    else:
        summary = (
            f"The model estimates a low **{prob * 100:.2f}%** probability of default, well below the "
            f"**{threshold * 100:.0f}%** decision threshold. The borrower profile aligns with **{label}** "
            f"repayment behavior."
        )

    drivers: List[str] = []
    debtinc = payload.get("DEBTINC")
    if debtinc is not None:
        if debtinc >= 40:
            drivers.append(
                f"**Elevated Debt-to-Income ({debtinc:.1f}%):** Exceeds the training median ({TRAINING_MEDIANS['DEBTINC']:.1f}%), increasing repayment strain."
            )
        elif debtinc <= 30:
            drivers.append(
                f"**Healthy Debt-to-Income ({debtinc:.1f}%):** Below the training median ({TRAINING_MEDIANS['DEBTINC']:.1f}%), supporting repayment capacity."
            )

    delinq = payload.get("DELINQ")
    if delinq is not None and delinq > 0:
        drivers.append(f"**Delinquent Credit Lines ({int(delinq)}):** Prior delinquencies strongly elevate default risk.")

    derog = payload.get("DEROG")
    if derog is not None and derog > 0:
        drivers.append(f"**Major Derogatory Reports ({int(derog)}):** Adverse credit events weigh heavily toward higher risk.")

    clage = payload.get("CLAGE")
    if clage is not None:
        if clage < 100:
            drivers.append(f"**Short Credit History ({clage:.0f} months):** Younger than the training median ({TRAINING_MEDIANS['CLAGE']:.0f} months).")
        elif clage >= 180:
            drivers.append(f"**Established Credit History ({clage:.0f} months):** Longer credit tenure reduces uncertainty.")

    loan, mortdue, value = payload.get("LOAN"), payload.get("MORTDUE"), payload.get("VALUE")
    if loan is not None and value is not None and value > 0:
        combined = (mortdue or 0.0) + loan
        ltv = (combined / value) * 100
        if ltv > 90:
            drivers.append(f"**High Combined LTV ({ltv:.1f}%):** Total debt against property value leaves a thin equity buffer.")
        elif ltv < 75:
            drivers.append(f"**Strong Collateral Buffer (Combined LTV {ltv:.1f}%):** Substantial home equity lowers loss exposure.")

    missing_fields = [k for k, v in payload.items() if v is None]
    if missing_fields:
        drivers.append(
            f"**Missing Inputs Imputed ({len(missing_fields)}):** Unprovided fields ({', '.join(missing_fields)}) were automatically imputed by the backend pipeline using training medians/modes."
        )

    if not drivers:
        drivers.append("All submitted credit indicators fall near typical portfolio medians.")

    return summary, drivers


# ------------------------------------------------------------------
# MAIN APPLICATION
# ------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    init_form_state()

    with st.spinner("Connecting to Mortgage Risk Analytics engine..."):
        is_healthy, health_msg, _ = get_cached_health()
        metadata, meta_source = get_cached_metadata(try_live=is_healthy)
        metrics, metrics_source = get_cached_metrics(try_live=is_healthy)
        importances = get_cached_feature_importances()
        hmeq_df = load_optional_hmeq_dataset()

    # Sidebar
    with st.sidebar:
        st.markdown("### 🏦 Risk Analytics Platform")
        pill_cls = "status-online" if is_healthy else "status-offline"
        pill_label = "API Online (Render)" if is_healthy else "API Sleeping / Unreachable"
        st.markdown(f'<span class="status-pill {pill_cls}">● {pill_label}</span>', unsafe_allow_html=True)
        st.caption(health_msg)

        if st.button("Refresh API Connection", width="stretch"):
            get_cached_health.clear()
            get_cached_metadata.clear()
            get_cached_metrics.clear()
            st.rerun()

        st.markdown("---")
        st.markdown("#### Model Snapshot")
        st.write(f"**Algorithm:** {metadata.get('model_name', 'Random Forest')}")
        st.write(f"**Decision Threshold:** `{metadata.get('selected_threshold', 0.35):.2f}`")
        st.write(f"**Input Features:** `{len(metadata.get('features', []))}`")
        st.write(f"**Target Variable:** `{metadata.get('target', 'BAD')}`")

        st.markdown("---")
        st.markdown("#### Quick Navigation")
        st.markdown(
            """
            - [A. Executive Overview](#a-executive-overview)
            - [B. Data Visualizations](#b-data-visualizations)
            - [C. Model Performance](#c-model-performance)
            - [D. Borrower Risk Prediction](#d-individual-borrower-risk-prediction)
            - [E. Model Information](#e-model-information)
            """
        )
        st.markdown("---")
        st.caption(f"Backend: `{API_URL}`")
        st.caption(f"[Open Interactive API Docs]({API_DOCS_URL})")

    # Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Credit Risk Intelligence & Underwriting Decision Support</div>
            <h1 class="hero-title">Mortgage Default Risk Analysis</h1>
            <p class="hero-subtitle">
                Portfolio default analytics, Random Forest model validation, and real-time borrower risk scoring powered by FastAPI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_healthy:
        st.warning(
            f"**Backend Notice:** {health_msg} Historical KPIs and model evaluation metrics remain available from repository artifacts, "
            "and clicking **Predict Default Risk** will automatically wake the Render service (up to ~45s on first cold start)."
        )

    # --------------------------------------------------------------
    # A. EXECUTIVE OVERVIEW
    # --------------------------------------------------------------
    st.markdown('<a id="a-executive-overview"></a>', unsafe_allow_html=True)
    render_section_header(
        "A. Executive Overview",
        "Interactive Historical Portfolio (HMEQ)",
    )
    st.caption(
        "Filter the historical Home Equity Loan (HMEQ) portfolio below to inspect segment risk. "
        "Model evaluation metrics in Section C remain fixed on the original benchmark splits."
    )

    filtered_df: Optional[pd.DataFrame] = None
    if hmeq_df is not None:
        bounds = get_filter_bounds(hmeq_df)
        init_portfolio_filters(bounds)

        with st.container(border=True):
            hdr_col, btn_col = st.columns([4, 1])
            with hdr_col:
                st.markdown("##### Portfolio Filter Controls")
            with btn_col:
                st.button(
                    "Reset All Filters",
                    width="stretch",
                    on_click=reset_portfolio_filters,
                    args=(bounds,),
                )

            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.multiselect(
                    "Loan Purpose (REASON)",
                    options=bounds["reason_opts"],
                    key="flt_reason",
                )
            with fc2:
                st.multiselect(
                    "Employment Category (JOB)",
                    options=bounds["job_opts"],
                    key="flt_job",
                )
            with fc3:
                d_min, d_max = bounds["delinq_bounds"]
                st.slider(
                    "Delinquencies (DELINQ)",
                    min_value=d_min,
                    max_value=d_max,
                    step=1,
                    key="flt_delinq",
                )

            fc4, fc5, fc6 = st.columns(3)
            with fc4:
                l_min, l_max = bounds["loan_bounds"]
                st.slider(
                    "Loan Amount (LOAN)",
                    min_value=l_min,
                    max_value=l_max,
                    step=500,
                    format="$%d",
                    key="flt_loan",
                )
            with fc5:
                dt_min, dt_max = bounds["debt_bounds"]
                st.slider(
                    "Debt-to-Income Ratio (DEBTINC)",
                    min_value=dt_min,
                    max_value=dt_max,
                    step=0.5,
                    format="%.1f%%",
                    key="flt_debtinc",
                )
            with fc6:
                y_min, y_max = bounds["yoj_bounds"]
                st.slider(
                    "Years on Job (YOJ)",
                    min_value=y_min,
                    max_value=y_max,
                    step=0.5,
                    format="%.1f yrs",
                    key="flt_yoj",
                )

        filtered_df = apply_portfolio_filters(hmeq_df, bounds)
        total_apps = len(filtered_df)
        default_cases = int((filtered_df["BAD"] == 1).sum()) if total_apps else 0
        non_default_cases = int((filtered_df["BAD"] == 0).sum()) if total_apps else 0
        default_rate_pct = (default_cases / total_apps * 100) if total_apps else 0.0
        full_count = len(hmeq_df)
        pct_remaining = (total_apps / full_count * 100) if full_count else 0.0

        st.caption(
            f"Showing **{total_apps:,}** of **{full_count:,}** historical applications "
            f"(**{pct_remaining:.1f}%** of portfolio). Narrowing a numeric slider filters to non-missing values in that range."
        )
    else:
        total_apps = HISTORICAL_STATS["total_applications"]
        default_cases = HISTORICAL_STATS["default_cases"]
        non_default_cases = HISTORICAL_STATS["non_default_cases"]
        default_rate_pct = HISTORICAL_STATS["default_rate_pct"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Applications",
            f"{total_apps:,}",
            "Filtered HMEQ loan records",
            variant="blue",
        )
    with k2:
        render_kpi_card(
            "Default Cases",
            f"{default_cases:,}",
            "Filtered BAD = 1 observations",
            variant="rose",
        )
    with k3:
        render_kpi_card(
            "Non-Default Cases",
            f"{non_default_cases:,}",
            "Filtered BAD = 0 observations",
            variant="emerald",
        )
    with k4:
        render_kpi_card(
            "Historical Default Rate",
            f"{default_rate_pct:.2f}%",
            f"{default_cases:,} defaults of {total_apps:,} loans" if total_apps else "No matching records",
            variant="amber",
        )

    # --------------------------------------------------------------
    # B. DATA VISUALIZATIONS
    # --------------------------------------------------------------
    st.markdown('<a id="b-data-visualizations"></a>', unsafe_allow_html=True)
    render_section_header(
        "B. Data Visualizations",
        "Dynamic Filtered Portfolio & Split Reference",
    )

    if filtered_df is not None and len(filtered_df) == 0:
        st.warning(
            "No applications match the current filter selection. "
            "Adjust the sliders/categories or click **Reset All Filters** above to restore all 5,960 records."
        )
    else:
        v1, v2 = st.columns(2)
        with v1:
            st.plotly_chart(build_class_distribution_chart(filtered_df), width="stretch")
        with v2:
            st.plotly_chart(build_dataset_split_chart(metadata), width="stretch")

        if filtered_df is not None:
            micro_charts = build_microdata_charts(filtered_df)
            row1 = [c for c in (micro_charts.get("reason"), micro_charts.get("job")) if c is not None]
            if row1:
                cols = st.columns(len(row1))
                for col, fig in zip(cols, row1):
                    with col:
                        st.plotly_chart(fig, width="stretch")

            row2 = [c for c in (micro_charts.get("loan"), micro_charts.get("debtinc")) if c is not None]
            if row2:
                cols = st.columns(len(row2))
                for col, fig in zip(cols, row2):
                    with col:
                        st.plotly_chart(fig, width="stretch")

            if micro_charts.get("comparison") is not None:
                st.plotly_chart(micro_charts["comparison"], width="stretch")
        else:
            st.info(
                "**Data Integrity Note:** The raw row-level HMEQ CSV dataset is not bundled in this deployment repository. "
                "Accordingly, granular charts requiring microdata (`REASON`, `JOB`, `LOAN`, `DEBTINC`, and class-level borrower comparisons) "
                "are omitted rather than fabricated."
            )

    # --------------------------------------------------------------
    # C. MODEL PERFORMANCE
    # --------------------------------------------------------------
    st.markdown('<a id="c-model-performance"></a>', unsafe_allow_html=True)
    render_section_header(
        "C. Model Performance",
        f"Held-Out Test Set (n = {metadata.get('test_records', 1192):,})",
        blue_badge=True,
    )
    st.caption(
        f"Out-of-sample evaluation of the trained **{metrics.get('Model', 'Random Forest')}** classifier at decision threshold "
        f"**{metrics.get('Threshold', 0.35):.2f}** · Source: `{metrics_source}`"
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%", "Overall test classification accuracy", "teal")
    with m2:
        render_kpi_card("Precision", f"{metrics['Precision'] * 100:.2f}%", "Predicted defaults that defaulted", "blue")
    with m3:
        render_kpi_card("Recall", f"{metrics['Recall'] * 100:.2f}%", "Actual defaults captured", "blue")
    with m4:
        render_kpi_card("F1 Score", f"{metrics['F1 Score'] * 100:.2f}%", "Harmonic mean of precision & recall", "teal")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    m5, m6, m7, m8 = st.columns(4)
    with m5:
        render_kpi_card("Balanced Accuracy", f"{metrics['Balanced Accuracy'] * 100:.2f}%", "Mean of sensitivity & specificity", "emerald")
    with m6:
        render_kpi_card("ROC-AUC", f"{metrics['AUC'] * 100:.2f}%", "Rank-ordering discrimination power", "emerald")
    with m7:
        render_kpi_card("Business Cost", f"{int(metrics['Business Cost']):,}", "Cost-weighted error on test set", "amber")
    with m8:
        render_kpi_card("Decision Threshold", f"{metrics['Threshold']:.2f}", "Probability cutoff for Default (1)", "amber")

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(build_metrics_bar_chart(metrics), width="stretch")
    with p2:
        if importances:
            st.plotly_chart(build_feature_importance_chart(importances), width="stretch")
        else:
            st.info("Feature importances could not be extracted from the model artifact in this environment.")

    split_evals = get_cached_split_evaluations(
        tuple(metadata.get("features", [])),
        str(metadata.get("target", "BAD")),
        float(metadata.get("selected_threshold", 0.35)),
        int(metadata.get("random_state", 42)),
    )
    if split_evals:
        st.markdown("#### Training, Validation & Testing Evaluation Breakdown")
        st.caption(
            "Computed directly from `backend/hmeq.csv` using the exact stratified 60% / 20% / 20% split "
            f"(`random_state={metadata.get('random_state', 42)}`) and the saved Random Forest pipeline at threshold "
            f"`{metadata.get('selected_threshold', 0.35):.2f}`."
        )

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            render_split_performance_card(
                "Training Performance",
                "In-sample fit (60% split)",
                split_evals["Training"],
                COLORS["teal"],
            )
        with sc2:
            render_split_performance_card(
                "Validation Performance",
                "Threshold tuning split (20%)",
                split_evals["Validation"],
                COLORS["blue"],
            )
        with sc3:
            render_split_performance_card(
                "Testing Performance",
                "Held-out evaluation split (20%)",
                split_evals["Testing"],
                "#a78bfa",
            )

        st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)
        st.markdown("#### Training vs. Validation vs. Testing Comparison")
        render_split_comparison_table(split_evals)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.plotly_chart(build_split_comparison_chart(split_evals), width="stretch")
        st.plotly_chart(build_confusion_matrices_chart(split_evals), width="stretch")
    else:
        st.info(
            "Dataset split evaluation tables require `backend/hmeq.csv` and `artifacts/random_forest_model.joblib`."
        )

    # --------------------------------------------------------------
    # D. INDIVIDUAL BORROWER RISK PREDICTION
    # --------------------------------------------------------------
    st.markdown('<a id="d-individual-borrower-risk-prediction"></a>', unsafe_allow_html=True)
    render_section_header(
        "D. Individual Borrower Risk Prediction",
        "Live FastAPI Scoring (/predict)",
    )
    st.caption(
        "Enter borrower application and credit bureau metrics across all 12 model features. "
        "Leave unknown fields empty — the backend pipeline handles missing-value imputation automatically."
    )

    # Preset buttons for effortless live demo
    st.markdown("**Quick Demonstration Profiles:**")
    pc1, pc2, pc3, pc4 = st.columns(4)
    if pc1.button("Load Low-Risk Profile", width="stretch"):
        apply_preset(BORROWER_PRESETS["Low-Risk Prime Applicant"])
        st.rerun()
    if pc2.button("Load Watchlist Profile", width="stretch"):
        apply_preset(BORROWER_PRESETS["Borderline Watchlist Applicant"])
        st.rerun()
    if pc3.button("Load High-Risk Profile", width="stretch"):
        apply_preset(BORROWER_PRESETS["High-Risk Delinquent Applicant"])
        st.rerun()
    if pc4.button("Clear All Fields", width="stretch"):
        apply_preset(None)
        st.session_state.pop("last_prediction", None)
        st.rerun()

    with st.form("borrower_prediction_form"):
        st.markdown("##### 1. Loan & Collateral Details")
        f1, f2, f3 = st.columns(3)
        with f1:
            loan = st.number_input(
                "LOAN — Loan Amount ($)",
                min_value=0.0,
                step=500.0,
                format="%.2f",
                placeholder="e.g. 16200.00",
                help=FEATURE_DESCRIPTIONS["LOAN"],
                key="input_LOAN",
            )
        with f2:
            mortdue = st.number_input(
                "MORTDUE — Mortgage Due ($)",
                min_value=0.0,
                step=1000.0,
                format="%.2f",
                placeholder="e.g. 65948.50",
                help=FEATURE_DESCRIPTIONS["MORTDUE"],
                key="input_MORTDUE",
            )
        with f3:
            value = st.number_input(
                "VALUE — Property Value ($)",
                min_value=0.0,
                step=1000.0,
                format="%.2f",
                placeholder="e.g. 90000.00",
                help=FEATURE_DESCRIPTIONS["VALUE"],
                key="input_VALUE",
            )

        st.markdown("##### 2. Borrower Profile")
        b1, b2, b3 = st.columns(3)
        with b1:
            reason = st.selectbox(
                "REASON — Loan Purpose",
                options=REASON_OPTIONS,
                format_func=lambda x: REASON_LABELS[x],
                help=FEATURE_DESCRIPTIONS["REASON"],
                key="input_REASON",
            )
        with b2:
            job = st.selectbox(
                "JOB — Employment Category",
                options=JOB_OPTIONS,
                format_func=lambda x: JOB_LABELS[x],
                help=FEATURE_DESCRIPTIONS["JOB"],
                key="input_JOB",
            )
        with b3:
            yoj = st.number_input(
                "YOJ — Years at Present Job",
                min_value=0.0,
                max_value=80.0,
                step=0.5,
                format="%.1f",
                placeholder="e.g. 7.0",
                help=FEATURE_DESCRIPTIONS["YOJ"],
                key="input_YOJ",
            )

        st.markdown("##### 3. Credit Bureau & Debt Indicators")
        c1, c2, c3 = st.columns(3)
        with c1:
            derog = st.number_input(
                "DEROG — Major Derogatory Reports",
                min_value=0.0,
                max_value=50.0,
                step=1.0,
                format="%.0f",
                placeholder="e.g. 0",
                help=FEATURE_DESCRIPTIONS["DEROG"],
                key="input_DEROG",
            )
            delinq = st.number_input(
                "DELINQ — Delinquent Credit Lines",
                min_value=0.0,
                max_value=50.0,
                step=1.0,
                format="%.0f",
                placeholder="e.g. 0",
                help=FEATURE_DESCRIPTIONS["DELINQ"],
                key="input_DELINQ",
            )
        with c2:
            clage = st.number_input(
                "CLAGE — Oldest Credit Line Age (months)",
                min_value=0.0,
                max_value=1500.0,
                step=5.0,
                format="%.1f",
                placeholder="e.g. 173.2",
                help=FEATURE_DESCRIPTIONS["CLAGE"],
                key="input_CLAGE",
            )
            ninq = st.number_input(
                "NINQ — Recent Credit Inquiries",
                min_value=0.0,
                max_value=50.0,
                step=1.0,
                format="%.0f",
                placeholder="e.g. 1",
                help=FEATURE_DESCRIPTIONS["NINQ"],
                key="input_NINQ",
            )
        with c3:
            clno = st.number_input(
                "CLNO — Total Number of Credit Lines",
                min_value=0.0,
                max_value=150.0,
                step=1.0,
                format="%.0f",
                placeholder="e.g. 20",
                help=FEATURE_DESCRIPTIONS["CLNO"],
                key="input_CLNO",
            )
            debtinc = st.number_input(
                "DEBTINC — Debt-to-Income Ratio (%)",
                min_value=0.0,
                max_value=200.0,
                step=0.5,
                format="%.2f",
                placeholder="e.g. 34.81",
                help=FEATURE_DESCRIPTIONS["DEBTINC"],
                key="input_DEBTINC",
            )

        submitted = st.form_submit_button(
            "Predict Default Risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        payload: Dict[str, Any] = {
            "LOAN": float(loan) if loan is not None else None,
            "MORTDUE": float(mortdue) if mortdue is not None else None,
            "VALUE": float(value) if value is not None else None,
            "REASON": None if reason == "Not provided" else reason,
            "JOB": None if job == "Not provided" else job,
            "YOJ": float(yoj) if yoj is not None else None,
            "DEROG": float(derog) if derog is not None else None,
            "DELINQ": float(delinq) if delinq is not None else None,
            "CLAGE": float(clage) if clage is not None else None,
            "NINQ": float(ninq) if ninq is not None else None,
            "CLNO": float(clno) if clno is not None else None,
            "DEBTINC": float(debtinc) if debtinc is not None else None,
        }
        validation_errors = validate_borrower_inputs(payload)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
        else:
            with st.spinner("Sending borrower profile to deployed FastAPI backend..."):
                try:
                    prediction_result = predict_borrower_risk(payload)
                    st.session_state["last_prediction"] = {
                        "payload": payload,
                        "result": prediction_result,
                    }
                    # Refresh health cache since the backend is definitely awake now
                    get_cached_health.clear()
                except (ValueError, RuntimeError) as exc:
                    st.error(f"Prediction failed: {exc}")

    if "last_prediction" in st.session_state:
        saved = st.session_state["last_prediction"]
        res = saved["result"]
        used_payload = saved["payload"]

        default_prob = float(res["default_probability"])
        non_default_prob = float(res["non_default_probability"])
        threshold = float(res["threshold"])
        label = res["prediction_label"]
        is_default = int(res["prediction"]) == 1

        st.markdown("#### Risk Assessment Output")
        banner_cls = "result-banner-default" if is_default else "result-banner-safe"
        headline = "HIGH RISK — CLASSIFIED AS DEFAULT" if is_default else "ACCEPTABLE RISK — CLASSIFIED AS NON-DEFAULT"
        st.markdown(
            f"""
            <div class="{banner_cls}">
                <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:#cbd5e1;">
                    Model Decision (Threshold = {threshold:.2f})
                </div>
                <div style="font-size:1.45rem;font-weight:750;color:#ffffff;margin-top:0.2rem;">
                    {headline}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        with r1:
            render_kpi_card(
                "Default Probability",
                f"{default_prob * 100:.2f}%",
                f"Decision cutoff: {threshold * 100:.0f}%",
                "rose" if is_default else "amber" if default_prob >= 0.20 else "teal",
            )
        with r2:
            render_kpi_card(
                "Non-Default Probability",
                f"{non_default_prob * 100:.2f}%",
                "Estimated repayment likelihood",
                "emerald",
            )
        with r3:
            render_kpi_card(
                "Final Classification",
                label,
                f"Model output code: {res['prediction']} ({res['model']})",
                "rose" if is_default else "emerald",
            )

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(build_probability_gauge(default_prob, threshold), width="stretch")
        with g2:
            st.plotly_chart(
                build_probability_comparison_bar(default_prob, non_default_prob, threshold),
                width="stretch",
            )

        summary_text, driver_notes = build_plain_language_explanation(used_payload, res)
        st.markdown("##### Plain-Language Risk Interpretation")
        st.markdown(summary_text)
        for note in driver_notes:
            st.markdown(f"- {note}")

        st.caption(f"*{res.get('disclaimer', 'This prediction is a model estimate, not a lending decision.')}*")

    # --------------------------------------------------------------
    # E. MODEL INFORMATION
    # --------------------------------------------------------------
    st.markdown('<a id="e-model-information"></a>', unsafe_allow_html=True)
    render_section_header(
        "E. Model Information",
        f"Source: {meta_source}",
        blue_badge=True,
    )

    info_col1, info_col2 = st.columns(2)
    features_list = metadata.get("features", [])
    num_features = metadata.get("numerical_features", [])
    cat_features = metadata.get("categorical_features", [])

    with info_col1:
        st.markdown(
            f"""
            <div class="info-panel">
                <div class="meta-table-row"><span class="meta-key">Project</span><span class="meta-val">{metadata.get('project', 'Mortgage Default Risk Analysis')}</span></div>
                <div class="meta-table-row"><span class="meta-key">Model Type</span><span class="meta-val">{metadata.get('model_name', 'Random Forest')} (300 trees, max_depth=10)</span></div>
                <div class="meta-table-row"><span class="meta-key">Number of Features</span><span class="meta-val">{len(features_list)} ({len(num_features)} numerical, {len(cat_features)} categorical)</span></div>
                <div class="meta-table-row"><span class="meta-key">Target Variable</span><span class="meta-val">{metadata.get('target', 'BAD')} (Positive class = {metadata.get('positive_class', 1)})</span></div>
                <div class="meta-table-row"><span class="meta-key">Classification Threshold</span><span class="meta-val">{metadata.get('selected_threshold', 0.35):.2f} (predicts Default if prob ≥ {metadata.get('selected_threshold', 0.35):.2f})</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with info_col2:
        total_split = (
            metadata.get("training_records", 3576)
            + metadata.get("validation_records", 1192)
            + metadata.get("test_records", 1192)
        )
        st.markdown(
            f"""
            <div class="info-panel">
                <div class="meta-table-row"><span class="meta-key">Dataset</span><span class="meta-val">{HISTORICAL_STATS['dataset_name']}</span></div>
                <div class="meta-table-row"><span class="meta-key">Total Records</span><span class="meta-val">{total_split:,} applications</span></div>
                <div class="meta-table-row"><span class="meta-key">Train / Val / Test Split</span><span class="meta-val">{metadata.get('training_records', 3576):,} / {metadata.get('validation_records', 1192):,} / {metadata.get('test_records', 1192):,}</span></div>
                <div class="meta-table-row"><span class="meta-key">Random State</span><span class="meta-val">{metadata.get('random_state', 42)}</span></div>
                <div class="meta-table-row"><span class="meta-key">Training Library</span><span class="meta-val">scikit-learn {metadata.get('sklearn_version', '1.8.0')}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("View All 12 Model Input Features & Descriptions"):
        feature_rows = [
            {
                "Feature": feat,
                "Type": "Categorical" if feat in cat_features else "Numerical",
                "Description": FEATURE_DESCRIPTIONS.get(feat, ""),
            }
            for feat in features_list
        ]
        st.dataframe(pd.DataFrame(feature_rows), width="stretch", hide_index=True)

    st.markdown("---")
    st.caption(
        "Mortgage Default Risk Analysis · FastAPI + Streamlit Risk Analytics Dashboard · "
        f"Endpoint: {API_URL}"
    )


if __name__ == "__main__":
    main()
