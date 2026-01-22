# ============================================================
# 04_feature_selection_boruta_stability_kstar.py
# Feature selection & model parsimony:
# - Outer CV: 5x3 repeated stratified
# - Boruta (RF + shadow features) to get "confirmed" features
# - Stability selection: 100 stratified resamples per outer fold,
#   keep features with selection frequency >= 60%
# - Candidate set: Boruta_confirmed ∩ stability_pass
# - Performance vs K curve (inner CV) + 1-SE rule to pick K*
# ============================================================

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from xgboost import XGBClassifier

from boruta import BorutaPy

warnings.filterwarnings("ignore")


# --------------------------
# Config
# --------------------------

@dataclass
class Config:
    random_state: int = 42
    outer_splits: int = 5
    outer_repeats: int = 3
    stability_resamples: int = 100
    stability_threshold: float = 0.60  # >=60%
    inner_splits: int = 5
    inner_repeats: int = 3
    k_min: int = 1
    # for performance-vs-K, we'll evaluate up to K_max (<= number of candidates)
    # 1-SE rule uses mean AUC and SE across inner CV folds


CFG = Config()


# --------------------------
# Helper functions
# --------------------------

def preprocess_numeric_matrix(X: pd.DataFrame) -> np.ndarray:
    """
    Median imputation + StandardScaler.
    Boruta requires numeric matrix with no missing values.
    """
    pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return pipe.fit_transform(X)


def boruta_confirmed_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    random_state: int = 42
) -> List[str]:
    """
    Run Boruta with RandomForest as base estimator.
    Return confirmed feature names.
    """
    rf = RandomForestClassifier(
        n_estimators=1000,
        random_state=random_state,
        n_jobs=-1,
        class_weight=None
    )

    boruta = BorutaPy(
        estimator=rf,
        n_estimators="auto",
        alpha=0.05,
        two_step=True,
        perc=100,
        random_state=random_state,
        verbose=0
    )
    boruta.fit(X, y)

    confirmed_mask = boruta.support_
    confirmed = [fn for fn, keep in zip(feature_names, confirmed_mask) if keep]
    return confirmed


def stability_selection_boruta(
    X_df: pd.DataFrame,
    y: pd.Series,
    feature_names: List[str],
    n_resamples: int = 100,
    random_state: int = 42
) -> pd.Series:
    """
    Stability selection by repeated stratified resampling.
    Each resample runs Boruta on the resampled subset and marks confirmed features.
    Output: selection frequency (0-1) per feature.
    """
    rng = np.random.default_rng(random_state)

    freq = pd.Series(0, index=feature_names, dtype=float)

    splitter = StratifiedShuffleSplit(
        n_splits=n_resamples,
        test_size=0.30,     # resample: use ~70% subset each time
        random_state=random_state
    )

    for i, (sub_idx, _) in enumerate(splitter.split(X_df, y)):
        X_sub = X_df.iloc[sub_idx]
        y_sub = y.iloc[sub_idx].values.astype(int)

        X_sub_mat = preprocess_numeric_matrix(X_sub)
        confirmed = boruta_confirmed_features(
            X_sub_mat, y_sub, feature_names=feature_names,
            random_state=int(rng.integers(1, 1_000_000))
        )
        freq.loc[confirmed] += 1

    freq = freq / n_resamples
    return freq.sort_values(ascending=False)


def xgb_feature_importance_rank(
    X_df: pd.DataFrame,
    y: pd.Series,
    feature_list: List[str],
    random_state: int = 42
) -> List[str]:
    """
    Train an XGBoost on given feature_list and rank features by importance.
    Uses 'gain' importance (typical for XGBoost).
    """
    # simple preprocessing (median impute + scale) for consistency
    pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_mat = pipe.fit_transform(X_df[feature_list])

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_estimators=500,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=-1
    )
    xgb.fit(X_mat, y.values.astype(int))

    booster = xgb.get_booster()
    score = booster.get_score(importance_type="gain")  # keys like "f0", "f1" ...
    # Map f{idx} -> feature name
    imp = {}
    for k, v in score.items():
        idx = int(k.replace("f", ""))
        imp[feature_list[idx]] = v

    # features absent in splits -> gain=0
    for f in feature_list:
        imp.setdefault(f, 0.0)

    ranked = sorted(feature_list, key=lambda f: imp[f], reverse=True)
    return ranked


def inner_cv_auc(
    X_df: pd.DataFrame,
    y: pd.Series,
    feature_subset: List[str],
    cfg: Config
) -> Tuple[float, float]:
    """
    Compute mean AUC and SE across inner CV (5x3 repeated).
    Uses XGBoost with fixed reasonable params (tuning happens elsewhere).
    """
    cv = RepeatedStratifiedKFold(
        n_splits=cfg.inner_splits,
        n_repeats=cfg.inner_repeats,
        random_state=cfg.random_state
    )

    aucs = []
    for tr_idx, va_idx in cv.split(X_df, y):
        X_tr, X_va = X_df.iloc[tr_idx][feature_subset], X_df.iloc[va_idx][feature_subset]
        y_tr, y_va = y.iloc[tr_idx].values.astype(int), y.iloc[va_idx].values.astype(int)

        # preprocess
        pipe = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        X_tr_mat = pipe.fit_transform(X_tr)
        X_va_mat = pipe.transform(X_va)

        # model
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=cfg.random_state,
            n_estimators=500,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            colsample_bytree=0.9,
            gamma=0.0,
            n_jobs=-1
        )
        model.fit(X_tr_mat, y_tr)
        y_prob = model.predict_proba(X_va_mat)[:, 1]
        aucs.append(roc_auc_score(y_va, y_prob))

    aucs = np.array(aucs)
    mean_auc = float(np.mean(aucs))
    se_auc = float(np.std(aucs, ddof=1) / np.sqrt(len(aucs)))
    return mean_auc, se_auc


def select_k_by_1se_rule(perf_df: pd.DataFrame) -> int:
    """
    1-SE rule:
    choose the smallest K such that mean_auc >= (max_mean_auc - se_at_max)
    where se_at_max is SE corresponding to the best mean AUC.
    """
    idx_max = perf_df["mean_auc"].idxmax()
    max_auc = perf_df.loc[idx_max, "mean_auc"]
    se_at_max = perf_df.loc[idx_max, "se_auc"]
    threshold = max_auc - se_at_max

    eligible = perf_df[perf_df["mean_auc"] >= threshold].sort_values("K")
    k_star = int(eligible.iloc[0]["K"])
    return k_star


# --------------------------
# Main
# --------------------------

def main():
    # -------------------------
    # 1) Load data
    # -------------------------
    data_path = "SFTS_clinical_data.csv"  # TODO
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Cannot find {data_path}.")

    df = pd.read_csv(data_path)

    target_col = "outcome"  # TODO
    y = encode_binary_outcome(df[target_col])
    X = df.drop(columns=[target_col])

    # IMPORTANT: This feature-selection script assumes all features are numeric.
    # If you have categorical variables, you should one-hot encode them BEFORE this step,
    # or specify them and add encoding; most SFTS lab indicators are numeric so OK.
    non_numeric = X.select_dtypes(include=["object", "category"]).columns.tolist()
    if len(non_numeric) > 0:
        raise ValueError(
            f"Non-numeric columns detected: {non_numeric}. "
            "Please one-hot encode them before Boruta/stability selection."
        )

    feature_names = X.columns.tolist()

    # -------------------------
    # 2) Outer CV (5x3) for leakage-safe feature selection
    # -------------------------
    outer_cv = RepeatedStratifiedKFold(
        n_splits=CFG.outer_splits,
        n_repeats=CFG.outer_repeats,
        random_state=CFG.random_state
    )

    fold_results = []

    # For aggregating stability frequencies across folds (optional)
    stability_freq_all = []

    for fold_id, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y), start=1):
        X_tr_df = X.iloc[tr_idx].reset_index(drop=True)
        y_tr = y.iloc[tr_idx].reset_index(drop=True)

        print("\n" + "=" * 70)
        print(f"Outer fold {fold_id}: n_train={len(tr_idx)}")

        # 2.1 Boruta confirmed on full outer-train
        X_tr_mat = preprocess_numeric_matrix(X_tr_df)
        confirmed = boruta_confirmed_features(
            X_tr_mat, y_tr.values.astype(int),
            feature_names=feature_names,
            random_state=CFG.random_state + fold_id
        )
        print(f"Boruta confirmed features: {len(confirmed)}")

        # 2.2 Stability selection via 100 stratified resamples
        freq = stability_selection_boruta(
            X_tr_df, y_tr,
            feature_names=feature_names,
            n_resamples=CFG.stability_resamples,
            random_state=CFG.random_state + fold_id
        )
        stability_freq_all.append(freq)

        stable = freq[freq >= CFG.stability_threshold].index.tolist()
        print(f"Stability-selected (>= {int(CFG.stability_threshold*100)}%): {len(stable)}")

        # 2.3 Candidate = confirmed ∩ stable
        candidate = sorted(list(set(confirmed).intersection(set(stable))))
        print(f"Candidate set (confirmed ∩ stable): {len(candidate)}")

        if len(candidate) < 2:
            print("Candidate set too small; skip performance-vs-K in this fold.")
            fold_results.append({
                "outer_fold": fold_id,
                "n_confirmed": len(confirmed),
                "n_stable": len(stable),
                "n_candidate": len(candidate),
                "K_star": None
            })
            continue

        # 2.4 Rank candidate features by XGBoost gain importance on outer-train
        ranked = xgb_feature_importance_rank(
            X_tr_df, y_tr, feature_list=candidate,
            random_state=CFG.random_state + fold_id
        )

        # 2.5 Performance vs K (inner CV)
        K_max = min(len(ranked), max(20, len(ranked)))  # you can cap if needed
        K_values = list(range(CFG.k_min, len(ranked) + 1))

        perf_rows = []
        for K in K_values:
            subset = ranked[:K]
            mean_auc, se_auc = inner_cv_auc(X_tr_df, y_tr, subset, CFG)
            perf_rows.append({"outer_fold": fold_id, "K": K, "mean_auc": mean_auc, "se_auc": se_auc})
            print(f"  K={K:02d}: AUC={mean_auc:.4f} ± {se_auc:.4f}")

        perf_df = pd.DataFrame(perf_rows)

        # 2.6 1-SE rule to pick K*
        k_star = select_k_by_1se_rule(perf_df)
        print(f"Selected K* by 1-SE rule: {k_star}")

        # Save fold-specific outputs
        fold_outdir = "feature_selection_outputs"
        os.makedirs(fold_outdir, exist_ok=True)

        perf_df.to_csv(os.path.join(fold_outdir, f"outerfold_{fold_id:02d}_performance_vs_K.csv"),
                       index=False, encoding="utf-8-sig")
        pd.Series(ranked).to_csv(os.path.join(fold_outdir, f"outerfold_{fold_id:02d}_ranked_features.csv"),
                                 index=False, header=False, encoding="utf-8-sig")
        freq.to_csv(os.path.join(fold_outdir, f"outerfold_{fold_id:02d}_stability_frequency.csv"),
                    encoding="utf-8-sig")

        # Plot performance vs K curve (mean ± 1SE)
        plt.figure()
        plt.plot(perf_df["K"], perf_df["mean_auc"], marker="o")
        plt.fill_between(
            perf_df["K"],
            perf_df["mean_auc"] - perf_df["se_auc"],
            perf_df["mean_auc"] + perf_df["se_auc"],
            alpha=0.2
        )
        plt.axvline(k_star, linestyle="--")
        plt.xlabel("Number of features (K)")
        plt.ylabel("Mean AUC (inner CV)")
        plt.title(f"Performance vs K (Outer fold {fold_id})")
        plt.tight_layout()
        plt.savefig(os.path.join(fold_outdir, f"outerfold_{fold_id:02d}_performance_vs_K.png"), dpi=300)
        plt.close()

        fold_results.append({
            "outer_fold": fold_id,
            "n_confirmed": len(confirmed),
            "n_stable": len(stable),
            "n_candidate": len(candidate),
            "K_star": int(k_star),
            "candidate_features": ";".join(candidate),
            "topKstar_features": ";".join(ranked[:k_star])
        })

    # -------------------------
    # 3) Summarize across outer folds
    # -------------------------
    outdir = "feature_selection_outputs"
    os.makedirs(outdir, exist_ok=True)

    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(os.path.join(outdir, "summary_outerfold_feature_selection.csv"),
                   index=False, encoding="utf-8-sig")

    # Aggregate K* across folds (e.g., median or mode)
    if fold_df["K_star"].notna().any():
        ks = fold_df["K_star"].dropna().astype(int).values
        print("\n" + "=" * 70)
        print(f"K* across folds: median={int(np.median(ks))}, mean={float(np.mean(ks)):.2f}")
        # You can choose final K* = 15 by rationale (stability + interpretability),
        # even if median differs slightly.

    # Aggregate stability frequency across folds (optional)
    if len(stability_freq_all) > 0:
        freq_mat = pd.concat(stability_freq_all, axis=1)
        freq_mean = freq_mat.mean(axis=1).sort_values(ascending=False)
        freq_mean.to_csv(os.path.join(outdir, "stability_frequency_mean_across_folds.csv"),
                         encoding="utf-8-sig")

    print("\nAll outputs saved to:", outdir)


if __name__ == "__main__":
    main()
