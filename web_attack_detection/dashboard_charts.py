"""Dark-mode Matplotlib and Seaborn chart builders for the Web Attack Detection dashboard."""

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#161920",
    "axes.edgecolor": "#2d323e",
    "axes.labelcolor": "#fafafa",
    "xtick.color": "#cfd3dc",
    "ytick.color": "#cfd3dc",
    "text.color": "#fafafa",
    "grid.color": "#262b36",
    "legend.facecolor": "#161920",
    "legend.edgecolor": "#2d323e",
})


def build_confusion_matrix_fig(y_test: np.ndarray, y_pred: np.ndarray, model_name: str) -> plt.Figure:
    """Render confusion matrix figure for a selected classifier."""
    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Normal (0)", "Attack (1)"]).plot(
        ax=ax, cmap="Reds", colorbar=False, values_format="d"
    )
    ax.set_title(model_name, fontweight="bold", pad=10)
    ax.grid(False)
    fig.tight_layout()
    return fig


def build_roc_curves_fig(y_test: np.ndarray, probs: Dict[str, np.ndarray]) -> plt.Figure:
    """Render overlaid ROC curves for all classifiers."""
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    for name, y_score in probs.items():
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc_val = roc_auc_score(y_test, y_score)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves Across Models", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def build_classification_bars_fig(clf_df: pd.DataFrame) -> plt.Figure:
    """Render grouped bar chart comparing Accuracy, Precision, Recall, and F1."""
    plot_df = clf_df.melt(
        id_vars="Model",
        value_vars=["Test Accuracy", "Test Precision", "Test Recall", "Test F1"],
        var_name="Metric",
        value_name="Score",
    )
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=18)
    ax.set_title("Classification Metric Comparison", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def build_feature_importance_fig(importances: np.ndarray, feature_names: List[str], top_n: int = 15) -> plt.Figure:
    """Render top-N Random Forest feature importances with clean human-readable labels."""
    top_s = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(top_n)
    labels = [
        f"Word: '{n[8:]}'" if n.startswith("tfidf_w_")
        else (f"Chars: '{n[8:]}'" if n.startswith("tfidf_c_") else n)
        for n in top_s.index
    ]
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    sns.barplot(x=top_s.values, y=labels, hue=labels, palette="rocket", legend=False, ax=ax)
    ax.set_xlabel("Gini Importance")
    ax.set_ylabel("Feature")
    ax.set_title(f"Top {top_n} Important Features (Random Forest)", fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def build_pred_vs_actual_fig(y_test: np.ndarray, y_pred: np.ndarray, model_name: str, target_label: str) -> plt.Figure:
    """Render Predicted vs Actual scatter plot for a regression model."""
    max_val = float(max(y_test.max(), y_pred.max(), 1.0))
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.scatter(y_test, y_pred, alpha=0.3, s=14, color="#4da6ff")
    ax.plot([0, max_val], [0, max_val], "--", color="#ff4b4b", lw=1.6)
    ax.set_xlabel(f"Actual {target_label}")
    ax.set_ylabel(f"Predicted {target_label}")
    ax.set_title(f"{model_name} — Predicted vs Actual", fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def build_residuals_fig(y_test: np.ndarray, y_pred: np.ndarray, model_name: str, target_label: str) -> plt.Figure:
    """Render Residuals vs Predicted scatter plot for a regression model."""
    resid = y_test - y_pred
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    ax.scatter(y_pred, resid, alpha=0.3, s=14, color="#ffa64d")
    ax.axhline(0, color="#ff4b4b", linestyle="--", lw=1.4)
    ax.set_xlabel(f"Predicted {target_label}")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(f"{model_name} — Residual Plot", fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def build_regression_metric_bars(res_df: pd.DataFrame) -> tuple[plt.Figure, plt.Figure]:
    """Render MAE/RMSE bar chart and R2 bar chart for regression comparison."""
    err_df = res_df.melt(id_vars="Model", value_vars=["Test MAE", "Test RMSE"], var_name="Metric", value_name="Error")
    fig_err, ax_err = plt.subplots(figsize=(5.4, 3.8))
    sns.barplot(data=err_df, x="Model", y="Error", hue="Metric", ax=ax_err, palette="Set1")
    ax_err.set_title("MAE & RMSE (Lower is Better)", fontweight="bold")
    ax_err.tick_params(axis="x", rotation=10)
    fig_err.tight_layout()

    fig_r2, ax_r2 = plt.subplots(figsize=(5.4, 3.8))
    sns.barplot(data=res_df, x="Model", y="Test R2", hue="Model", palette="Blues_d", legend=False, ax=ax_r2)
    ax_r2.set_title("R² Score (Higher is Better)", fontweight="bold")
    ax_r2.set_ylim(0, 1.05)
    ax_r2.tick_params(axis="x", rotation=10)
    fig_r2.tight_layout()
    return fig_err, fig_r2


def build_triage_and_agreement_figs(combo_df: pd.DataFrame) -> tuple[plt.Figure, plt.Figure]:
    """Render stacked triage breakdown chart and classifier vs severity agreement boxplot."""
    fig_t, ax_t = plt.subplots(figsize=(5.4, 4.0))
    ct = pd.crosstab(combo_df["Triage_Decision"], combo_df["Actual_Label"]).reindex(["Block", "Flag for Review", "Allow"])
    ct.plot(kind="bar", stacked=True, color={"Valid": "#4da6ff", "Anomalous": "#ff4b4b"}, ax=ax_t)
    ax_t.set_title("Triage Decisions by True Class", fontweight="bold")
    ax_t.set_xlabel("Triage Action")
    ax_t.set_ylabel("Requests")
    ax_t.tick_params(axis="x", rotation=0)
    fig_t.tight_layout()

    fig_a, ax_a = plt.subplots(figsize=(5.4, 4.0))
    order_out = ["TP (Attack Caught)", "FN (Attack Missed)", "FP (False Alarm)", "TN (Normal Allowed)"]
    sns.boxplot(
        data=combo_df, x="Clf_Outcome", y="Pred_Severity", hue="Clf_Outcome",
        order=order_out, palette="coolwarm", legend=False, ax=ax_a,
    )
    ax_a.set_title("Classifier vs Severity Agreement", fontweight="bold")
    ax_a.set_xlabel("")
    ax_a.set_ylabel("Predicted Severity (0-100)")
    ax_a.tick_params(axis="x", rotation=14)
    fig_a.tight_layout()
    return fig_t, fig_a


def build_dataset_balance_fig(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> plt.Figure:
    """Render class distribution before and after duplicate removal."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, data, title in [
        (axes[0], df_raw, f"Raw Dataset (n = {len(df_raw):,})"),
        (axes[1], df_clean, f"Deduplicated Dataset (n = {len(df_clean):,})"),
    ]:
        counts = data["Class"].value_counts().reindex(["Valid", "Anomalous"])
        bars = ax.bar(counts.index, counts.values, color=["#4da6ff", "#ff4b4b"], edgecolor="#2d323e")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Requests")
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 300,
                f"{int(h):,}\n({h / len(data) * 100:.1f}%)",
                ha="center", va="bottom", fontsize=9,
            )
        ax.set_ylim(0, max(counts.values) * 1.22)
    fig.tight_layout()
    return fig
