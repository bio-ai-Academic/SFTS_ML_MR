# ============================================================
# 05_shap_explainability.py
# Explainable AI for Boruta-XGBoost model (K*=15):
# - SHAP summary plot (global importance)
# - Individual explanations: waterfall + force plot
# - Quantify "low variance SHAP" phenomenon (e.g., PLR)
# ============================================================

from __future__ import annotations

import os
import warnings
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import shap

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from xgboost import XGBClassifier

from preprocessing_feature_engineering import (
    split_data_stratified,
    encode_binary_outcome,
    report_class_balance
)

warnings.filterwarnings("ignore")


# --------------------------
# Config
# --------------------------

RANDOM_STATE = 42
TARGET_COL = "outcome"  # TODO: change
DATA_PATH = "SFTS_clinical_data.csv"  # TODO: change

# Set your final 15 features here (order doesn't matter)
# You can paste the exact 15 feature names from your Boruta-XGBoost results.
KSTAR_FEATURES: List[str] = [
    # TODO: replace with your final 15 features, e.g.:
    # "IL6", "TNF_alpha", "PLR", "AST", "ALB", ...
]

# Saved model path (optional)
MODEL_PATH = "best_BorutaXGBoost.joblib"


# --------------------------
# Helpers
# --------------------------

def build_preprocess_pipeline() -> Pipeline:
    """
    Median imputation + StandardScaler, consistent with your Methods.
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def fit_boruta_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> XGBClassifier:
    """
    Train an XGBoost classifier with reasonable fixed hyperparameters.
    (If you already tuned hyperparameters in previous steps, load that model instead.)
    """
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        gamma=0.0,
        n_jobs=-1
    )
    model.fit(X_train, y_train.values.astype(int))
    return model


def pick_typical_cases(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    high_risk_threshold: float = 0.5
) -> Tuple[int, int]:
    """
    Pick 1 typical death case (y=1) and 1 typical survival case (y=0):
      - death: among y=1, choose probability closest to median of death probs
      - survival: among y=0, choose probability closest to median of survival probs
    This yields more "representative" rather than extreme cases.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    death_idx = np.where(y_true == 1)[0]
    surv_idx  = np.where(y_true == 0)[0]
    if len(death_idx) == 0 or len(surv_idx) == 0:
        raise ValueError("Need both classes in test set to pick typical cases.")

    death_probs = y_prob[death_idx]
    surv_probs  = y_prob[surv_idx]

    death_target = np.median(death_probs)
    surv_target  = np.median(surv_probs)

    death_pick = death_idx[np.argmin(np.abs(death_probs - death_target))]
    surv_pick  = surv_idx[np.argmin(np.abs(surv_probs - surv_target))]

    return int(death_pick), int(surv_pick)


def save_shap_force_plot_html(
    force_plot,
    out_html: str
) -> None:
    """
    Save SHAP force plot to HTML file.
    """
    shap.save_html(out_html, force_plot)


def summarize_low_variance_feature(
    X: pd.DataFrame,
    shap_values: np.ndarray,
    feature_names: List[str],
    feature_of_interest: str
) -> pd.DataFrame:
    """
    Provide numeric evidence for the 'low-variance SHAP' explanation:
    - compare raw feature std and SHAP std across features
    """
    if feature_of_interest not in feature_names:
        raise ValueError(f"{feature_of_interest} not in feature_names.")

    # shap_values shape: (n_samples, n_features)
    raw_std = X[feature_names].std(axis=0, ddof=1)
    shap_std = pd.Series(np.std(shap_values, axis=0, ddof=1), index=feature_names)

    df = pd.DataFrame({
        "raw_std": raw_std,
        "shap_std": shap_std,
        "mean_abs_shap": pd.Series(np.mean(np.abs(shap_values), axis=0), index=feature_names)
    }).sort_values("mean_abs_shap", ascending=False)

    # Add ranks
    df["raw_std_rank"] = df["raw_std"].rank(ascending=False, method="min").astype(int)
    df["shap_std_rank"] = df["shap_std"].rank(ascending=False, method="min").astype(int)
    df["mean_abs_shap_rank"] = df["mean_abs_shap"].rank(ascending=False, method="min").astype(int)

    # Put feature_of_interest on top for convenience
    top = df.loc[[feature_of_interest]]
    rest = df.drop(index=feature_of_interest)
    out = pd.concat([top, rest], axis=0)
    return out


# --------------------------
# Main
# --------------------------

def main():
    # -------------------------
    # 1) Load data and split
    # -------------------------
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Cannot find {DATA_PATH}.")

    df = pd.read_csv(DATA_PATH)

    y = encode_binary_outcome(df[TARGET_COL])
    X = df.drop(columns=[TARGET_COL])

    if len(KSTAR_FEATURES) == 0:
        raise ValueError(
            "KSTAR_FEATURES is empty. Please paste your final 15 Boruta features."
        )

    missing = [f for f in KSTAR_FEATURES if f not in X.columns]
    if len(missing) > 0:
        raise ValueError(f"These K* features are missing from data columns: {missing}")

    X = X[KSTAR_FEATURES]

    # independent split same as Methods
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )
    report_class_balance(y_train, "train")
    report_class_balance(y_test, "test")

    # -------------------------
    # 2) Preprocess (fit on train only)
    # -------------------------
    preprocess = build_preprocess_pipeline()
    X_train_p = preprocess.fit_transform(X_train)
    X_test_p = preprocess.transform(X_test)

    # Keep feature names (after preprocessing, still same order)
    feat_names = KSTAR_FEATURES

    # -------------------------
    # 3) Train or load model
    # -------------------------
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Loaded model: {MODEL_PATH}")
    else:
        model = fit_boruta_xgboost(
            pd.DataFrame(X_train_p, columns=feat_names),
            y_train,
            random_state=RANDOM_STATE
        )
        joblib.dump(model, MODEL_PATH)
        print(f"Trained and saved model: {MODEL_PATH}")

    # quick test AUC for sanity
    y_prob = model.predict_proba(X_test_p)[:, 1]
    auc = roc_auc_score(y_test.values.astype(int), y_prob)
    print(f"Test AUC (Boruta-XGBoost K*=15): {auc:.4f}")

    # -------------------------
    # 4) SHAP explainer
    # -------------------------
    # For tree models, TreeExplainer is the standard and fast choice.
    explainer = shap.TreeExplainer(model)

    # SHAP values for test set
    X_test_df = pd.DataFrame(X_test_p, columns=feat_names)
    shap_values = explainer.shap_values(X_test_df)  # (n_samples, n_features)

    outdir = "figures_shap"
    os.makedirs(outdir, exist_ok=True)

    # -------------------------
    # 5) SHAP summary plot (global)
    # -------------------------
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_test_df,
        show=False,
        plot_type="dot",
        max_display=min(20, len(feat_names))
    )
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "Figure_SHAP_summary.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Optionally: bar-type global importance
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_test_df,
        show=False,
        plot_type="bar",
        max_display=min(20, len(feat_names))
    )
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "Figure_SHAP_importance_bar.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Save global importance table
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    imp_df = pd.DataFrame({"Feature": feat_names, "MeanAbsSHAP": mean_abs_shap}) \
        .sort_values("MeanAbsSHAP", ascending=False)
    imp_df.to_csv(os.path.join(outdir, "Table_SHAP_global_importance.csv"),
                  index=False, encoding="utf-8-sig")

    # -------------------------
    # 6) Individual explanations: typical death & survival
    # -------------------------
    death_i, surv_i = pick_typical_cases(y_test.values.astype(int), y_prob)

    # Waterfall plots (new SHAP API expects Explanation objects)
    base_value = explainer.expected_value
    # For binary classification in some versions, expected_value may be scalar
    # Ensure consistent handling:
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.array(base_value).ravel()[0])

    # Create Explanation objects
    exp_death = shap.Explanation(
        values=shap_values[death_i, :],
        base_values=base_value,
        data=X_test_df.iloc[death_i, :].values,
        feature_names=feat_names
    )
    exp_surv = shap.Explanation(
        values=shap_values[surv_i, :],
        base_values=base_value,
        data=X_test_df.iloc[surv_i, :].values,
        feature_names=feat_names
    )

    # Waterfall - death
    plt.figure()
    shap.plots.waterfall(exp_death, max_display=min(15, len(feat_names)), show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "Figure_SHAP_waterfall_death.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Waterfall - survival
    plt.figure()
    shap.plots.waterfall(exp_surv, max_display=min(15, len(feat_names)), show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "Figure_SHAP_waterfall_survival.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Force plots (HTML recommended)
    # Note: matplotlib force plot exists but HTML is clearer & standard in papers as supplementary.
    force_death = shap.force_plot(base_value, shap_values[death_i, :], X_test_df.iloc[death_i, :], feature_names=feat_names)
    force_surv  = shap.force_plot(base_value, shap_values[surv_i, :],  X_test_df.iloc[surv_i, :], feature_names=feat_names)

    save_shap_force_plot_html(force_death, os.path.join(outdir, "Figure_SHAP_force_death.html"))
    save_shap_force_plot_html(force_surv,  os.path.join(outdir, "Figure_SHAP_force_survival.html"))

    # Save chosen typical cases info
    case_info = pd.DataFrame([
        {"Case": "Typical death", "index_in_testset": death_i, "y_true": int(y_test.iloc[death_i]), "y_prob": float(y_prob[death_i])},
        {"Case": "Typical survival", "index_in_testset": surv_i, "y_true": int(y_test.iloc[surv_i]), "y_prob": float(y_prob[surv_i])},
    ])
    case_info.to_csv(os.path.join(outdir, "Table_typical_cases.csv"), index=False, encoding="utf-8-sig")

    # -------------------------
    # 7) Quantify "low-variance SHAP" phenomenon (e.g., PLR)
    # -------------------------
    # If PLR exists in your 15 features, this will produce a table to support your discussion.
    feature_of_interest = "PLR"  # TODO: ensure matches your column name exactly
    if feature_of_interest in feat_names:
        lowvar_df = summarize_low_variance_feature(
            X=X_test.reset_index(drop=True),  # raw-scale values of selected features
            shap_values=shap_values,
            feature_names=feat_names,
            feature_of_interest=feature_of_interest
        )
        lowvar_df.to_csv(os.path.join(outdir, f"Table_low_variance_SHAP_{feature_of_interest}.csv"),
                         encoding="utf-8-sig")
        print(f"Saved low-variance evidence table for {feature_of_interest}.")
    else:
        print(f"Feature '{feature_of_interest}' not in K* features; skip low-variance evidence table.")

    print("\nAll SHAP outputs saved to:", outdir)
    print("Global importance top 10:\n", imp_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
