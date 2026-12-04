"""Interactive Plotly visualizations styled for dark navy fintech risk analytics."""

from typing import Any, Dict, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import COLORS, HISTORICAL_STATS


def _apply_dark_layout(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=COLORS["text"]), x=0.02, y=0.95),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 28, 49, 0.55)",
        font=dict(color=COLORS["text"], family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=24, r=24, t=48, b=32),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor=COLORS["teal"], font_color=COLORS["text"]),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    return fig


def build_class_distribution_chart(df: Optional[pd.DataFrame] = None) -> go.Figure:
    """Donut chart of Non-Default vs Default cases computed from filtered dataset (or historical totals)."""
    if df is not None and "BAD" in df.columns:
        non_defaults = int((df["BAD"] == 0).sum())
        defaults = int((df["BAD"] == 1).sum())
        total = non_defaults + defaults
    else:
        non_defaults = HISTORICAL_STATS["non_default_cases"]
        defaults = HISTORICAL_STATS["default_cases"]
        total = HISTORICAL_STATS["total_applications"]

    labels = ["Non-Default (BAD = 0)", "Default (BAD = 1)"]
    values = [non_defaults, defaults]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(
                    colors=[COLORS["teal"], COLORS["rose"]],
                    line=dict(color=COLORS["bg"], width=2),
                ),
                textinfo="label+percent",
                textfont=dict(size=12, color=COLORS["text"]),
                hovertemplate="<b>%{label}</b><br>Applications: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#94a3b8'>Filtered Loans</span>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color=COLORS["text"]),
        showarrow=False,
    )
    fig = _apply_dark_layout(fig, "Default vs Non-Default Distribution", height=360)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.12, x=0.2))
    return fig


def build_dataset_split_chart(metadata: Dict) -> go.Figure:
    """Bar chart showing train/validation/test record counts from model_metadata.json."""
    splits = [
        ("Training Set", metadata.get("training_records", 0), COLORS["teal"]),
        ("Validation Set", metadata.get("validation_records", 0), COLORS["blue"]),
        ("Held-Out Test Set", metadata.get("test_records", 0), "#818cf8"),
    ]
    total = sum(s[1] for s in splits) or 1
    names = [s[0] for s in splits]
    counts = [s[1] for s in splits]
    colors = [s[2] for s in splits]
    pcts = [f"{(c / total) * 100:.0f}% ({c:,})" for c in counts]

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=counts,
                text=pcts,
                textposition="outside",
                textfont=dict(color=COLORS["text"], size=12),
                marker=dict(color=colors, line=dict(width=0)),
                hovertemplate="<b>%{x}</b><br>Records: %{y:,}<extra></extra>",
            )
        ]
    )
    fig = _apply_dark_layout(fig, "Dataset Split Architecture (Stratified Partition)", height=360)
    fig.update_yaxes(title="Number of Applications", range=[0, max(counts) * 1.22 if counts else 10])
    return fig


def build_metrics_bar_chart(metrics: Dict) -> go.Figure:
    """Horizontal bar chart of percentage-based test-set evaluation metrics."""
    metric_keys = [
        ("ROC-AUC", metrics.get("AUC", 0) * 100),
        ("Accuracy", metrics.get("Accuracy", 0) * 100),
        ("Balanced Accuracy", metrics.get("Balanced Accuracy", 0) * 100),
        ("Precision", metrics.get("Precision", 0) * 100),
        ("F1 Score", metrics.get("F1 Score", 0) * 100),
        ("Recall", metrics.get("Recall", 0) * 100),
    ]
    metric_keys.reverse()
    labels = [m[0] for m in metric_keys]
    vals = [m[1] for m in metric_keys]
    bar_colors = [
        COLORS["teal"] if v >= 85 else COLORS["blue"] if v >= 75 else COLORS["amber"]
        for v in vals
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=labels,
                orientation="h",
                text=[f"{v:.2f}%" for v in vals],
                textposition="outside",
                marker=dict(color=bar_colors),
                hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    fig = _apply_dark_layout(fig, "Test-Set Classification Metrics (%)", height=360)
    fig.update_xaxes(range=[0, 108], title="Score (%)")
    return fig


def build_feature_importance_chart(importances: Dict[str, float]) -> go.Figure:
    """Horizontal bar chart of aggregated Random Forest feature importances."""
    items = list(importances.items())[:12]
    items.reverse()
    names = [k for k, _ in items]
    vals = [v * 100 for _, v in items]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                marker=dict(
                    color=vals,
                    colorscale=[[0, "#1e3a5f"], [0.5, COLORS["blue"]], [1, COLORS["teal_light"]]],
                ),
                hovertemplate="<b>%{y}</b><br>Relative Importance: %{x:.2f}%<extra></extra>",
            )
        ]
    )
    fig = _apply_dark_layout(fig, "Model Feature Importance (Random Forest Split Contribution)", height=360)
    fig.update_xaxes(range=[0, max(vals) * 1.22 if vals else 35], title="Importance Share (%)")
    return fig


def build_probability_gauge(default_prob: float, threshold: float = 0.35) -> go.Figure:
    """Gauge indicator centered around the 0.35 classification threshold."""
    prob_pct = default_prob * 100
    thresh_pct = threshold * 100
    bar_color = COLORS["rose"] if default_prob >= threshold else (
        COLORS["amber"] if default_prob >= 0.20 else COLORS["emerald"]
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 36, "color": COLORS["text"]}},
            title={"text": f"Default Probability (Threshold: {thresh_pct:.0f}%)", "font": {"size": 14, "color": COLORS["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": COLORS["muted"]},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "#0f172a",
                "borderwidth": 1,
                "bordercolor": COLORS["border"],
                "steps": [
                    {"range": [0, 20], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [20, thresh_pct], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [thresh_pct, 100], "color": "rgba(244, 63, 94, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig = _apply_dark_layout(fig, "", height=280)
    fig.update_layout(margin=dict(l=24, r=24, t=36, b=16))
    return fig


def build_probability_comparison_bar(default_prob: float, non_default_prob: float, threshold: float = 0.35) -> go.Figure:
    """Side-by-side probability comparison bar with threshold reference."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Non-Default", "Default"],
                y=[non_default_prob * 100, default_prob * 100],
                text=[f"{non_default_prob * 100:.2f}%", f"{default_prob * 100:.2f}%"],
                textposition="outside",
                marker=dict(color=[COLORS["emerald"], COLORS["rose"]]),
                hovertemplate="<b>%{x}</b><br>Probability: %{y:.2f}%<extra></extra>",
            )
        ]
    )
    fig.add_hline(
        y=threshold * 100,
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text=f"Decision Threshold ({threshold * 100:.0f}%)",
        annotation_position="top right",
        annotation_font_color=COLORS["amber"],
    )
    fig = _apply_dark_layout(fig, "Predicted Outcome Probabilities", height=280)
    fig.update_yaxes(range=[0, 112], title="Probability (%)")
    return fig


def build_microdata_charts(df: pd.DataFrame) -> Dict[str, Optional[go.Figure]]:
    """
    Build optional HMEQ microdata charts ONLY when an authentic HMEQ dataset CSV is present.
    Returns a dict of named Plotly figures.
    """
    charts: Dict[str, Optional[go.Figure]] = {}
    if "BAD" not in df.columns:
        return charts

    if "REASON" in df.columns:
        sub = df.dropna(subset=["REASON", "BAD"]).groupby("REASON")["BAD"].agg(["mean", "count"]).reset_index()
        if not sub.empty:
            sub["rate"] = sub["mean"] * 100
            fig = go.Figure(
                go.Bar(
                    x=sub["REASON"],
                    y=sub["rate"],
                    text=[f"{r:.1f}% (n={n:,})" for r, n in zip(sub["rate"], sub["count"])],
                    textposition="outside",
                    marker_color=COLORS["blue"],
                    hovertemplate="<b>%{x}</b><br>Default Rate: %{y:.2f}%<extra></extra>",
                )
            )
            fig = _apply_dark_layout(fig, "Default Rate by Loan Purpose (REASON)", height=340)
            fig.update_yaxes(title="Default Rate (%)", range=[0, max(sub["rate"].max() * 1.25, 10)])
            charts["reason"] = fig

    if "JOB" in df.columns:
        sub = df.dropna(subset=["JOB", "BAD"]).groupby("JOB")["BAD"].agg(["mean", "count"]).reset_index()
        if not sub.empty:
            sub["rate"] = sub["mean"] * 100
            sub = sub.sort_values("rate", ascending=False)
            fig = go.Figure(
                go.Bar(
                    x=sub["JOB"],
                    y=sub["rate"],
                    text=[f"{r:.1f}%" for r in sub["rate"]],
                    textposition="outside",
                    marker_color=COLORS["teal"],
                    customdata=sub["count"],
                    hovertemplate="<b>%{x}</b><br>Default Rate: %{y:.2f}%<br>Applications: %{customdata:,}<extra></extra>",
                )
            )
            fig = _apply_dark_layout(fig, "Default Rate by Employment Category (JOB)", height=340)
            fig.update_yaxes(title="Default Rate (%)", range=[0, max(sub["rate"].max() * 1.25, 10)])
            charts["job"] = fig

    if "LOAN" in df.columns:
        clean = df.dropna(subset=["LOAN", "BAD"]).copy()
        if not clean.empty:
            clean["Outcome"] = clean["BAD"].map({0: "Non-Default", 1: "Default"})
            fig = px.histogram(
                clean,
                x="LOAN",
                color="Outcome",
                nbins=35,
                barmode="overlay",
                color_discrete_map={"Non-Default": COLORS["teal"], "Default": COLORS["rose"]},
                opacity=0.68,
            )
            fig = _apply_dark_layout(fig, "Loan Amount (LOAN) Distribution", height=340)
            fig.update_xaxes(title="Loan Amount ($)")
            fig.update_yaxes(title="Count")
            charts["loan"] = fig

    if "DEBTINC" in df.columns:
        clean = df.dropna(subset=["DEBTINC", "BAD"]).copy()
        if not clean.empty:
            clean["Outcome"] = clean["BAD"].map({0: "Non-Default", 1: "Default"})
            fig = px.histogram(
                clean,
                x="DEBTINC",
                color="Outcome",
                nbins=35,
                barmode="overlay",
                color_discrete_map={"Non-Default": COLORS["blue"], "Default": COLORS["rose"]},
                opacity=0.68,
            )
            fig = _apply_dark_layout(fig, "Debt-to-Income Ratio (DEBTINC) Distribution", height=340)
            fig.update_xaxes(title="Debt-to-Income Ratio (%)")
            fig.update_yaxes(title="Count")
            charts["debtinc"] = fig

    compare_cols = [c for c in ["DEBTINC", "DELINQ", "DEROG", "CLAGE", "LOAN", "VALUE"] if c in df.columns]
    if compare_cols:
        grouped = df.groupby("BAD")[compare_cols].median().T
        if 0 in grouped.columns and 1 in grouped.columns:
            comp_df = pd.DataFrame(
                {
                    "Feature": grouped.index,
                    "Non-Default Median": grouped[0].values,
                    "Default Median": grouped[1].values,
                }
            )
            # Normalize to Non-Default = 1.0 for multi-scale comparison while showing actual medians on hover
            norm_non_def = [1.0] * len(comp_df)
            norm_def = [
                (d / nd if nd not in (0, None) else (1.0 + d))
                for nd, d in zip(comp_df["Non-Default Median"], comp_df["Default Median"])
            ]
            fig = go.Figure(
                data=[
                    go.Bar(
                        name="Non-Default (Median)",
                        x=comp_df["Feature"],
                        y=norm_non_def,
                        customdata=comp_df["Non-Default Median"],
                        marker_color=COLORS["teal"],
                        hovertemplate="<b>%{x}</b><br>Non-Default Median: %{customdata:,.2f}<extra></extra>",
                    ),
                    go.Bar(
                        name="Default (Median)",
                        x=comp_df["Feature"],
                        y=norm_def,
                        customdata=comp_df["Default Median"],
                        marker_color=COLORS["rose"],
                        hovertemplate="<b>%{x}</b><br>Default Median: %{customdata:,.2f}<extra></extra>",
                    ),
                ]
            )
            fig = _apply_dark_layout(fig, "Borrower Characteristics Comparison (Default vs Non-Default Medians)", height=360)
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="Relative Scale (Non-Default = 1.0)")
            charts["comparison"] = fig

    return charts


def build_split_comparison_chart(split_evals: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Grouped bar chart comparing Training, Validation, and Testing metrics."""
    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "Balanced Accuracy",
    ]
    split_styles = [
        ("Training", COLORS["teal"]),
        ("Validation", COLORS["blue"]),
        ("Testing", "#a78bfa"),
    ]

    fig = go.Figure()
    for split_name, color in split_styles:
        metrics = split_evals.get(split_name, {})
        y_vals = [metrics.get(m, 0.0) * 100 for m in metric_names]
        n_records = metrics.get("n", 0)
        fig.add_trace(
            go.Bar(
                name=f"{split_name} (n={n_records:,})",
                x=metric_names,
                y=y_vals,
                text=[f"{v:.2f}%" for v in y_vals],
                textposition="outside",
                textfont=dict(size=10, color=COLORS["text"]),
                marker_color=color,
                hovertemplate=f"<b>{split_name}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig = _apply_dark_layout(
        fig,
        "Model Generalization: Training vs. Validation vs. Testing (%)",
        height=400,
    )
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(range=[0, 112], title="Score (%)")
    return fig


def build_confusion_matrices_chart(split_evals: Dict[str, Dict[str, Any]]) -> go.Figure:
    """1x3 subplot of confusion matrices across Training, Validation, and Testing sets."""
    splits = ["Training", "Validation", "Testing"]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[
            f"{s} (n={split_evals[s]['n']:,})" for s in splits if s in split_evals
        ],
        horizontal_spacing=0.09,
    )

    x_labels = ["Pred: Non-Default", "Pred: Default"]
    y_labels = ["Actual: Non-Default", "Actual: Default"]

    for idx, split_name in enumerate(splits, start=1):
        m = split_evals[split_name]
        z = [[m["TN"], m["FP"]], [m["FN"], m["TP"]]]
        total = m["n"] or 1
        text_grid = [
            [f"TN: {m['TN']:,}<br>({m['TN']/total*100:.1f}%)", f"FP: {m['FP']:,}<br>({m['FP']/total*100:.1f}%)"],
            [f"FN: {m['FN']:,}<br>({m['FN']/total*100:.1f}%)", f"TP: {m['TP']:,}<br>({m['TP']/total*100:.1f}%)"],
        ]
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=x_labels,
                y=y_labels,
                text=text_grid,
                texttemplate="%{text}",
                textfont=dict(size=12, color="#f8fafc"),
                colorscale=[[0, "#131c31"], [0.4, "#1d4ed8"], [1, COLORS["teal"]]],
                showscale=False,
                hovertemplate=(
                    f"<b>{split_name}</b><br>"
                    "%{y} | %{x}<br>Count: %{z:,}<extra></extra>"
                ),
            ),
            row=1,
            col=idx,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=idx)
        if idx > 1:
            fig.update_yaxes(showticklabels=False, row=1, col=idx)

    fig = _apply_dark_layout(
        fig,
        "Confusion Matrices Across Dataset Splits (Threshold = 0.35)",
        height=340,
    )
    fig.update_layout(margin=dict(l=30, r=24, t=68, b=36))
    return fig
