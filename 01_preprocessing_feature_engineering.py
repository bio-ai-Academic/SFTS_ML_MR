# ============================================================
# Preprocessing & Feature Engineering for SFTS Mortality Model
# - Median imputation for numeric features
# - Label encoding: death=1, survival=0
# - Train/test split: 70/30 with stratification
# - StandardScaler for numeric features
# - SMOTE within training pipeline (no data leakage)
# ============================================================

from __future__ import annotations

import os
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def encode_binary_outcome(
    y: pd.Series,
    death_values: Optional[List[str]] = None,
    survival_values: Optional[List[str]] = None
) -> pd.Series:
    """
    Convert outcome to binary: death=1, survival=0.
    Supports:
      - already-binary (0/1)
      - text labels (e.g., '死亡', '存活', 'dead', 'alive')
      - mixed types
    """
    if death_values is None:
        death_values = ["死亡", "dead", "died", "death", "deceased", "1", 1, True]
    if survival_values is None:
        survival_values = ["存活", "alive", "survived", "survival", "0", 0, False]

    # If already numeric 0/1:
    if pd.api.types.is_numeric_dtype(y):
        uniq = set(pd.Series(y).dropna().unique().tolist())
        if uniq.issubset({0, 1}):
            return y.astype(int)

    y_str = y.astype(str).str.strip().str.lower()

    death_set = set([str(v).strip().lower() for v in death_values])
    surv_set  = set([str(v).strip().lower() for v in survival_values])

    y_bin = pd.Series(index=y.index, dtype="Int64")
    y_bin[y_str.isin(death_set)] = 1
    y_bin[y_str.isin(surv_set)] = 0

    if y_bin.isna().any():
        bad_vals = sorted(set(y[y_bin.isna()].astype(str).tolist()))
        raise ValueError(
            f"Outcome contains unmapped labels: {bad_vals}. "
            f"Please extend death_values/survival_values."
        )
    return y_bin.astype(int)


def build_preprocess_transformer(
    X: pd.DataFrame,
    categorical_features: Optional[List[str]] = None
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Build ColumnTransformer:
      - numeric: median imputation + StandardScaler
      - categorical (optional): most_frequent imputation + OneHotEncoder(handle_unknown='ignore')
    """
    if categorical_features is None:
        # Auto-detect object/category columns as categorical
        categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_features = [c for c in X.columns if c not in categorical_features]

    numeric_pipe = ImbPipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    transformers = [("num", numeric_pipe, numeric_features)]

    if len(categorical_features) > 0:
        cat_pipe = ImbPipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", cat_pipe, categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )

    return preprocessor, numeric_features, categorical_features


def split_data_stratified(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.30,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    70/30 split with stratification on outcome.
    """
    y = encode_binary_outcome(df[target_col])
    X = df.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_training_pipeline(
    X_train: pd.DataFrame,
    categorical_features: Optional[List[str]] = None,
    smote_random_state: int = 42,
    smote_k_neighbors: int = 5
) -> ImbPipeline:
    """
    Build training pipeline that includes:
      - preprocessing (impute + scale + optional onehot)
      - SMOTE oversampling (applied ONLY during .fit on training folds)
    NOTE:
      - This pipeline is intended to be combined with a classifier later,
        e.g., ('clf', XGBClassifier(...))
    """
    preprocessor, num_feats, cat_feats = build_preprocess_transformer(
        X_train, categorical_features=categorical_features
    )

    # SMOTE works on numeric matrices; after preprocessing+onehot, features are numeric.
    smote = SMOTE(
        random_state=smote_random_state,
        k_neighbors=smote_k_neighbors
    )

    pipe = ImbPipeline(steps=[
        ("preprocess", preprocessor),
        ("smote", smote),
        # ("clf", ... )  # you will add model here in the modeling section
    ])
    return pipe


def report_class_balance(y: pd.Series, name: str = "dataset") -> None:
    """
    Print class distribution.
    """
    vc = y.value_counts().sort_index()
    total = vc.sum()
    ratio = (vc / total).round(4)
    print(f"\n[{name}] class distribution (0=survival,1=death):")
    for cls in [0, 1]:
        n = int(vc.get(cls, 0))
        r = float(ratio.get(cls, 0.0))
        print(f"  class {cls}: n={n}, proportion={r}")


if __name__ == "__main__":
    # -------------------------
    # 1) Load your data
    # -------------------------
    # Example: df = pd.read_excel("SFTS_data.xlsx") or read_csv
    data_path = "SFTS_clinical_data.csv"  # TODO: change to your file
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Cannot find {data_path}. Please set correct path."
        )

    df = pd.read_csv(data_path)

    # -------------------------
    # 2) Define outcome column
    # -------------------------
    target_col = "outcome"  # TODO: change to your column name (e.g., '死亡结局' / 'status')

    # -------------------------
    # 3) Stratified train/test split (70/30)
    # -------------------------
    X_train, X_test, y_train, y_test = split_data_stratified(
        df, target_col=target_col, test_size=0.30, random_state=42
    )

    report_class_balance(y_train, "train (before SMOTE)")
    report_class_balance(y_test,  "test")

    # -------------------------
    # 4) Build preprocessing+SMOTE pipeline
    # -------------------------
    # If you have categorical variables and want to specify explicitly:
    # categorical_features = ["sex", "comorbidity_group"]
    categorical_features = None  # auto-detect object/category columns

    prep_smote_pipe = build_training_pipeline(
        X_train,
        categorical_features=categorical_features,
        smote_random_state=42,
        smote_k_neighbors=5
    )

    # -------------------------
    # 5) Demonstrate "fit_resample" effect (optional sanity check)
    # -------------------------
    # In real modeling, you do NOT call fit_resample manually.
    # SMOTE will be applied internally during pipeline.fit() inside CV folds.
    X_train_processed = prep_smote_pipe.named_steps["preprocess"].fit_transform(X_train, y_train)
    X_res, y_res = prep_smote_pipe.named_steps["smote"].fit_resample(X_train_processed, y_train)

    print("\n[train] After SMOTE resampling (sanity check):")
    report_class_balance(pd.Series(y_res), "train (after SMOTE)")
    print(f"Processed feature matrix shape: before={X_train_processed.shape}, after={X_res.shape}")
