# ============================================================
# 02_ml_benchmarking_gridsearchcv.py
# Multi-model benchmarking for SFTS mortality prediction
# Models: LR, RF, SVM, XGBoost
# CV: RepeatedStratifiedKFold (5 folds x 3 repeats)
# Tuning: GridSearchCV with AUC as primary metric
# Final evaluation: independent test set (true generalization)
# ============================================================

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedStratifiedKFold, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from imblearn.pipeline import Pipeline as ImbPipeline

# XGBoost
from xgboost import XGBClassifier

# Import helper functions from step 01
# Make sure 01_preprocessing_feature_engineering.py is in same folder or in PYTHONPATH.
from preprocessing_feature_engineering import (   # <-- if you keep the recommended filename in step 01
    split_data_stratified,
    build_preprocess_transformer,
    encode_binary_outcome,
    report_class_balance
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


@dataclass
class ModelSpec:
    name: str
    estimator: Any
    param_grid: Dict[str, List[Any]]


def build_full_pipeline(
    X_train: pd.DataFrame,
    estimator: Any,
    categorical_features: List[str] | None = None,
    smote_random_state: int = 42
) -> ImbPipeline:
    """
    Full training pipeline: preprocess -> SMOTE -> classifier
    Preprocess includes:
      - numeric median imputation + StandardScaler
      - optional categorical imputation + one-hot
    """
    from imblearn.over_sampling import SMOTE
    preprocessor, _, _ = build_preprocess_transformer(X_train, categorical_features=categorical_features)

    pipe = ImbPipeline(steps=[
        ("preprocess", preprocessor),
        ("smote", SMOTE(random_state=smote_random_state)),
        ("clf", estimator),
    ])
    return pipe


def evaluate_on_test(
    fitted_model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Evaluate fitted pipeline on independent test set.
    Uses predict_proba if available; otherwise decision_function.
    """
    # probability / score
    if hasattr(fitted_model, "predict_proba"):
        y_prob = fitted_model.predict_proba(X_test)[:, 1]
    else:
        # fallback for models without predict_proba
        scores = fitted_model.decision_function(X_test)
        # min-max normalize to 0-1 for thresholding (only for reporting)
        y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    out = {
        "AUC": float(roc_auc_score(y_test, y_prob)),
        "AP": float(average_precision_score(y_test, y_prob)),
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Sensitivity": float(recall_score(y_test, y_pred, zero_division=0)),  # recall
        "Specificity": float(tn / (tn + fp + 1e-12)),
        "F1": float(f1_score(y_test, y_pred, zero_division=0)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }
    return out


def main():
    # -------------------------
    # 1) Load data
    # -------------------------
    data_path = "SFTS_clinical_data.csv"  # TODO: change
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Cannot find {data_path}. Please set correct path.")

    df = pd.read_csv(data_path)

    # -------------------------
    # 2) Define outcome and split (70/30 stratified)
    # -------------------------
    target_col = "outcome"  # TODO: change to your label column
    y_all = encode_binary_outcome(df[target_col])
    X_all = df.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = split_data_stratified(
        df, target_col=target_col, test_size=0.30, random_state=42
    )

    report_class_balance(y_train, "train")
    report_class_balance(y_test, "test")

    # Optional: specify categorical variables if you have any
    # categorical_features = ["sex", "comorbidity_group"]
    categorical_features = None  # auto-detect object/category columns

    # -------------------------
    # 3) CV strategy: 5 folds x 3 repeats
    # -------------------------
    cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=42
    )

    # -------------------------
    # 4) Define models + grids
    # NOTE: all params must be prefixed with 'clf__' because classifier step name is "clf"
    # -------------------------
    models: List[ModelSpec] = []

    # Logistic Regression (liblinear works well for small data; saga supports more)
    lr = LogisticRegression(
        max_iter=2000,
        solver="liblinear",
        class_weight=None,  # because we handle imbalance by SMOTE
        random_state=42
    )
    lr_grid = {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__penalty": ["l1", "l2"],
    }
    models.append(ModelSpec("LogisticRegression", lr, lr_grid))

    # Random Forest
    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    )
    rf_grid = {
        "clf__n_estimators": [200, 500, 800],
        "clf__max_depth": [None, 3, 5, 8],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2", 0.5],
    }
    models.append(ModelSpec("RandomForest", rf, rf_grid))

    # SVM (enable probability for ROC-AUC on predict_proba)
    svm = SVC(
        probability=True,
        random_state=42
    )
    svm_grid = {
        "clf__C": [0.1, 1, 10, 100],
        "clf__kernel": ["rbf", "linear"],
        "clf__gamma": ["scale", "auto"],  # used for rbf
    }
    models.append(ModelSpec("SVM", svm, svm_grid))

    # XGBoost
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        # scale_pos_weight is optional because we are using SMOTE,
        # but you can still tune it if needed.
        use_label_encoder=False
    )
    xgb_grid = {
        "clf__n_estimators": [200, 500, 800],
        "clf__max_depth": [2, 3, 4, 5],
        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "clf__subsample": [0.7, 0.9, 1.0],
        "clf__colsample_bytree": [0.7, 0.9, 1.0],
        "clf__gamma": [0, 0.5, 1.0],
    }
    models.append(ModelSpec("XGBoost", xgb, xgb_grid))

    # -------------------------
    # 5) Run GridSearchCV for each model (AUC as primary)
    # -------------------------
    results_rows = []
    best_estimators = {}

    for spec in models:
        print("\n" + "=" * 70)
        print(f"Model: {spec.name}")

        pipe = build_full_pipeline(
            X_train=X_train,
            estimator=spec.estimator,
            categorical_features=categorical_features,
            smote_random_state=42
        )

        gs = GridSearchCV(
            estimator=pipe,
            param_grid=spec.param_grid,
            scoring="roc_auc",      # primary objective
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=0,
            return_train_score=False
        )

        gs.fit(X_train, y_train)

        print(f"Best CV AUC: {gs.best_score_:.4f}")
        print(f"Best params: {gs.best_params_}")

        best_estimators[spec.name] = gs.best_estimator_

        # -------------------------
        # 6) Independent test evaluation (true generalization)
        # -------------------------
        test_metrics = evaluate_on_test(
            fitted_model=gs.best_estimator_,
            X_test=X_test,
            y_test=y_test,
            threshold=0.5
        )

        print("Test metrics:")
        for k in ["AUC", "AP", "Accuracy", "F1", "Sensitivity", "Specificity", "Precision"]:
            print(f"  {k}: {test_metrics[k]:.4f}")

        row = {
            "Model": spec.name,
            "Best_CV_AUC": float(gs.best_score_),
            **{k: v for k, v in test_metrics.items()},
            "Best_Params": str(gs.best_params_),
        }
        results_rows.append(row)

    # -------------------------
    # 7) Save summary table
    # -------------------------
    res_df = pd.DataFrame(results_rows).sort_values(by="AUC", ascending=False)
    out_path = "Table_model_benchmarking_testset.csv"
    res_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("Benchmarking completed.")
    print(f"Saved: {out_path}")
    print("\nTop models by test AUC:")
    print(res_df[["Model", "AUC", "Accuracy", "F1", "Sensitivity", "Specificity", "Precision"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
