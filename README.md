# SFTS_ML_MR

Machine learning–based mortality risk prediction and Mendelian randomization analysis  
for Severe Fever with Thrombocytopenia Syndrome (SFTS)

---

## 📌 Overview

This repository contains all analysis scripts used in the study:

> **“Machine learning–based mortality risk prediction and causal inference of metabolic–inflammatory–immune mechanisms in SFTS”**

The project integrates:
- **Machine learning (ML)** for early mortality risk prediction
- **Explainable AI (SHAP)** for model interpretation
- **Mendelian randomization (MR)** for causal inference of metabolic–inflammatory–immune pathways

All analyses are organized as a **fully reproducible, stepwise pipeline**, corresponding exactly to the Methods and Results sections of the manuscript.

---

## 📂 Repository Structure

```text
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── 01_preprocessing_feature_engineering.py
│   ├── 02_ml_model_benchmarking.py
│   ├── 03_model_performance_evaluation.py
│   ├── 04_boruta_feature_selection.py
│   ├── 05_boruta_xgboost_model.py
│   ├── 06_shap_interpretation.py
│   ├── 07_gwas_data_mapping.R
│   ├── 08_iv_selection_qc.R
│   ├── 09_mr_core_analysis.R
│   ├── 10_pathway_construction_spearman.R
│   └── 11_mr_batch_runner_from_selected_paths.R
├── data/
│   ├── example_clinical_data.csv        # anonymized demo structure only
│   └── gwas_dataset_mapping_validated.csv
└── mr_batch_step11/
    ├── summary_all_paths.csv
    └── ...
