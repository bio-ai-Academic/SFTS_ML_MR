# ============================================================
# 03_model_evaluation_and_plots.py
# Multi-dimensional evaluation:
# - ROC + AUC with bootstrap 95% CI
# - PR curve + AP
# - Calibration curve
# - Decision Curve Analysis (DCA)
# - Confusion matrix + metrics
# ============================================================

from __future__ import annotations

import os
import json
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.calibration import calibration_curve

# Import helpers from step 01
from preprocessing_feature_engineering import (
    split_data_stratified,
    encode_binary_outcome,
    report_class_balance
)

# Optional: load best estimators saved by step 02
# If you didn't save models, you can re-fit them in this script
import joblib


# --------------------------
# Utilities
# --------------------------

def get_pred_proba(model, X: pd.DataFrame) -> np.ndarray:
    """
    Return predicted probability for positive class.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    # fallback
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        return (s - s.min()) / (s.max() - s.min() + 1e-12)
    raise AttributeError("Model has neither predict_proba nor decision_function.")


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Stratified bootstrap for AUC 95% CI:
    - resample positives and negatives separately to keep class ratio
    Returns: (auc, ci_low, ci_high)
    """
    rng = np.random.default_rng(seed)

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes must be present for AUC CI.")

    aucs = []
    for _ in range(n_boot):
        boot_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        boot_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        boot_idx = np.concatenate([boot_pos, boot_neg])
        aucs.append(roc_auc_score(y_true[boot_idx], y_prob[boot_idx]))

    aucs = np.array(aucs)
    auc = roc_auc_score(y_true, y_prob)
    ci_low, ci_high = np.percentile(aucs, [2.5, 97.5])
    return float(auc), float(ci_low), float(ci_high)


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Confusion matrix + metrics at given threshold.
    """
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    out = {
        "threshold": float(threshold),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(tn / (tn + fp + 1e-12)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "AP": float(average_precision_score(y_true, y_prob)),
    }
    return out


# --------------------------
# Plotting functions
# --------------------------

def plot_roc_curves(
    y_true: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    outpath: str,
    title: str = "ROC Curves"
) -> pd.DataFrame:
    """
    Plot ROC curves for multiple models.
    Also compute bootstrap AUC 95%CI per model.
    Returns a dataframe summary.
    """
    plt.figure()
    summary_rows = []

    for name, y_prob in prob_dict.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc, lo, hi = bootstrap_auc_ci(y_true, y_prob, n_boot=2000, seed=42)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f}, 95%CI {lo:.3f}-{hi:.3f})")
        summary_rows.append({"Model": name, "AUC": auc, "AUC_CI_low": lo, "AUC_CI_high": hi})

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

    return pd.DataFrame(summary_rows).sort_values("AUC", ascending=False)


def plot_pr_curves(
    y_true: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    outpath: str,
    title: str = "Precision-Recall Curves"
) -> pd.DataFrame:
    """
    Plot PR curves for multiple models; report AP.
    """
    plt.figure()
    rows = []

    for name, y_prob in prob_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
        rows.append({"Model": name, "AP": float(ap)})

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

    return pd.DataFrame(rows).sort_values("AP", ascending=False)


def plot_calibration(
    y_true: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    outpath: str,
    n_bins: int = 10,
    title: str = "Calibration Curves"
) -> None:
    """
    Reliability diagram: predicted probability vs observed fraction.
    """
    plt.figure()
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")

    for name, y_prob in prob_dict.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
        plt.plot(mean_pred, frac_pos, marker="o", label=name)

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(title)
    plt.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def decision_curve_net_benefit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray
) -> np.ndarray:
    """
    Net benefit for a model across threshold probabilities.
    NB(t) = TP/N - FP/N * t/(1-t)
    """
    y_true = np.asarray(y_true).astype(int)
    N = len(y_true)
    nb = np.zeros_like(thresholds, dtype=float)

    for i, t in enumerate(thresholds):
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        nb[i] = (tp / N) - (fp / N) * (t / (1 - t + 1e-12))
    return nb


def plot_dca(
    y_true: np.ndarray,
    prob_dict: Dict[str, np.ndarray],
    outpath: str,
    thresholds: Optional[np.ndarray] = None,
    title: str = "Decision Curve Analysis"
) -> None:
    """
    Plot DCA for multiple models + 'treat all' + 'treat none'.
    """
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    plt.figure()

    # Treat-none: NB = 0 for all thresholds
    plt.plot(thresholds, np.zeros_like(thresholds), linestyle="--", label="Treat none")

    # Treat-all:
    # If treat all as positive, TP = #pos, FP = #neg
    y_true = np.asarray(y_true).astype(int)
    N = len(y_true)
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    nb_all = (pos / N) - (neg / N) * (thresholds / (1 - thresholds + 1e-12))
    plt.plot(thresholds, nb_all, linestyle="--", label="Treat all")

    for name, y_prob in prob_dict.items():
        nb = decision_curve_net_benefit(y_true, y_prob, thresholds)
        plt.plot(thresholds, nb, label=name)

    plt.xlabel("Threshold probability")
    plt.ylabel("Net benefit")
    plt.title(title)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    outpath: str,
    threshold: float = 0.5,
    title: str = "Confusion Matrix"
) -> Dict[str, Any]:
    """
    Plot confusion matrix heatmap-like (matplotlib only) and return metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title + f" (threshold={threshold:.2f})")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Survival(0)", "Death(1)"])
    plt.yticks(tick_marks, ["Survival(0)", "Death(1)"])

    # add numbers
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()

    return compute_metrics_at_threshold(y_true, y_prob, threshold=threshold)


# --------------------------
# Main
# --------------------------

def main():
    # -------------------------
    # 1) Load data and split
    # -------------------------
    data_path = "SFTS_clinical_data.csv"  # TODO
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Cannot find {data_path}.")

    df = pd.read_csv(data_path)
    target_col = "outcome"  # TODO

    X_train, X_test, y_train, y_test = split_data_stratified(
        df, target_col=target_col, test_size=0.30, random_state=42
    )

    report_class_balance(y_train, "train")
    report_class_balance(y_test, "test")

    # -------------------------
    # 2) Load fitted best models (from step 02)
    # -------------------------
    # Recommended: in step 02, after GridSearchCV you save best estimators:
    # joblib.dump(gs.best_estimator_, f"best_{modelname}.joblib")
    #
    # Here we load them. Adjust names to match your own saving convention.
    model_files = {
        "LogisticRegression": "best_LogisticRegression.joblib",
        "RandomForest": "best_RandomForest.joblib",
        "SVM": "best_SVM.joblib",
        "XGBoost": "best_XGBoost.joblib",
        # If you have Boruta-XGBoost later:
        # "Boruta-XGBoost": "best_BorutaXGBoost.joblib",
    }

    models = {}
    for name, fp in model_files.items():
        if os.path.exists(fp):
            models[name] = joblib.load(fp)

    if len(models) == 0:
        raise FileNotFoundError(
            "No saved model files found. "
            "Please save best estimators in step 02 using joblib.dump()."
        )

    # -------------------------
    # 3) Predict probabilities on independent test set
    # -------------------------
    prob_dict = {name: get_pred_proba(m, X_test) for name, m in models.items()}
    y_true = y_test.values.astype(int)

    # -------------------------
    # 4) Output directory
    # -------------------------
    outdir = "figures_eval"
    os.makedirs(outdir, exist_ok=True)

    # -------------------------
    # 5) ROC + bootstrap CI
    # -------------------------
    roc_summary = plot_roc_curves(
        y_true, prob_dict,
        outpath=os.path.join(outdir, "Figure_ROC.png"),
        title="ROC curves on independent test set"
    )
    roc_summary.to_csv(os.path.join(outdir, "Table_AUC_bootstrap_CI.csv"), index=False, encoding="utf-8-sig")

    # -------------------------
    # 6) PR curve + AP
    # -------------------------
    pr_summary = plot_pr_curves(
        y_true, prob_dict,
        outpath=os.path.join(outdir, "Figure_PR.png"),
        title="PR curves on independent test set"
    )
    pr_summary.to_csv(os.path.join(outdir, "Table_AP.csv"), index=False, encoding="utf-8-sig")

    # -------------------------
    # 7) Calibration curves
    # -------------------------
    plot_calibration(
        y_true, prob_dict,
        outpath=os.path.join(outdir, "Figure_Calibration.png"),
        n_bins=10,
        title="Calibration curves on independent test set"
    )

    # -------------------------
    # 8) DCA
    # -------------------------
    plot_dca(
        y_true, prob_dict,
        outpath=os.path.join(outdir, "Figure_DCA.png"),
        thresholds=np.linspace(0.01, 0.99, 99),
        title="Decision curve analysis on independent test set"
    )

    # -------------------------
    # 9) Confusion matrix + metrics at threshold=0.5 for each model
    # -------------------------
    metrics_rows = []
    for name, y_prob in prob_dict.items():
        met = plot_confusion_matrix(
            y_true, y_prob,
            outpath=os.path.join(outdir, f"Figure_CM_{name}.png"),
            threshold=0.5,
            title=f"Confusion matrix: {name}"
        )
        met["Model"] = name
        metrics_rows.append(met)

    metrics_df = pd.DataFrame(metrics_rows).sort_values(by="AUC", ascending=False)
    metrics_df.to_csv(os.path.join(outdir, "Table_test_metrics_threshold0p5.csv"), index=False, encoding="utf-8-sig")

    print("\nSaved figures and tables to:", outdir)
    print(metrics_df[["Model", "AUC", "AP", "Accuracy", "F1", "Sensitivity", "Specificity", "Precision", "TP", "FP", "TN", "FN"]].to_string(index=False))


if __name__ == "__main__":
    main()
