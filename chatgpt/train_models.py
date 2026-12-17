#!/usr/bin/env python
"""Train and compare Random Forest and XGBoost on cleaned binary-classification data.

Imputation is fitted inside each CV fold via Pipeline. Test sets are used only
for final metrics. XGBoost learning curves use an internal validation subset
drawn exclusively from the corresponding training set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


TARGET = "Outcome / Target"
ROW_ID = "original_excel_row"
FEATURES = [
    "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
    "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
    "Diabetes_Pedigree_Func", "Age",
]


def make_xgb(seed: int, params: dict | None = None) -> XGBClassifier:
    base = dict(
        objective="binary:logistic", eval_metric="logloss",
        random_state=seed, n_jobs=-1, tree_method="hist",
    )
    if params:
        base.update(params)
    return XGBClassifier(**base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="cleaned_data.csv",
                        help="Input cleaned CSV (default: cleaned_data.csv)")
    parser.add_argument("--output-dir", default="model_outputs",
                        help="Directory for results, split IDs and plots (default: model_outputs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.csv)

    required = [ROW_ID, TARGET, *FEATURES]
    missing_cols = [c for c in required if c not in data.columns]
    if missing_cols:
        raise ValueError(f"CSV missing required columns: {missing_cols}")
    data = data[required].sort_values(ROW_ID).reset_index(drop=True)
    data[TARGET] = pd.to_numeric(data[TARGET], errors="raise").astype(int)
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")
    X = data[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = data[TARGET]
    row_ids = data[ROW_ID].astype(int)

    split_specs = [("80_20", 0.20), ("70_30", 0.30)]
    membership = []
    results = []
    cv_folds = args.cv_folds

    rf_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(random_state=args.seed, n_jobs=-1,
                                        class_weight="balanced")),
    ])
    rf_grid = {
        "model__n_estimators": [300, 500],
        "model__max_depth": [None, 10],
        "model__min_samples_leaf": [1, 3],
    }
    xgb_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", make_xgb(args.seed)),
    ])
    xgb_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.1],
    }

    for split_name, test_size in split_specs:
        # Data has been sorted by original Excel row before split; fixed seed
        # makes the memberships repeatable for this dataset and sklearn version.
        idx_train, idx_test = train_test_split(
            np.arange(len(data)), test_size=test_size, random_state=args.seed,
            stratify=y,
        )
        X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
        y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]
        ids_train, ids_test = row_ids.iloc[idx_train], row_ids.iloc[idx_test]
        for rid in ids_train:
            membership.append({"split": split_name, "partition": "train",
                               "original_excel_row": int(rid)})
        for rid in ids_test:
            membership.append({"split": split_name, "partition": "test",
                               "original_excel_row": int(rid)})

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=args.seed)
        configs = [
            ("RandomForest", rf_pipe, rf_grid),
            ("XGBoost", xgb_pipe, xgb_grid),
        ]
        for model_name, pipe, grid in configs:
            search = GridSearchCV(
                pipe, grid, scoring="average_precision", cv=cv,
                n_jobs=-1, refit=True, return_train_score=False,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_
            pred = best.predict(X_test)
            prob = best.predict_proba(X_test)[:, 1]
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            results.append({
                "split": split_name,
                "model": model_name,
                "train_rows": len(idx_train),
                "test_rows": len(idx_test),
                "train_positive": int(y_train.sum()),
                "test_positive": int(y_test.sum()),
                "cv_best_average_precision": float(search.best_score_),
                "test_average_precision": float(average_precision_score(y_test, prob)),
                "test_roc_auc": float(roc_auc_score(y_test, prob)),
                "test_precision_positive": float(precision_score(y_test, pred, zero_division=0)),
                "test_recall_positive": float(recall_score(y_test, pred, zero_division=0)),
                "test_f1_positive": float(f1_score(y_test, pred, zero_division=0)),
                "test_accuracy": float(accuracy_score(y_test, pred)),
                "confusion_matrix_tn_fp_fn_tp": json.dumps(cm.tolist()),
                "best_hyperparameters": json.dumps(search.best_params_, sort_keys=True),
            })

            if model_name == "XGBoost":
                # Internal holdout from training partition only for learning curve.
                inner_tr, inner_val = train_test_split(
                    np.arange(len(X_train)), test_size=0.20,
                    random_state=args.seed, stratify=y_train,
                )
                imputer = SimpleImputer(strategy="median")
                X_inner_tr = imputer.fit_transform(X_train.iloc[inner_tr])
                X_inner_val = imputer.transform(X_train.iloc[inner_val])
                curve_model = make_xgb(args.seed, {
                    "n_estimators": search.best_params_["model__n_estimators"],
                    "max_depth": search.best_params_["model__max_depth"],
                    "learning_rate": search.best_params_["model__learning_rate"],
                })
                curve_model.fit(
                    X_inner_tr, y_train.iloc[inner_tr],
                    eval_set=[(X_inner_tr, y_train.iloc[inner_tr]),
                              (X_inner_val, y_train.iloc[inner_val])],
                    verbose=False,
                )
                history = curve_model.evals_result()
                rounds = np.arange(1, len(history["validation_0"]["logloss"]) + 1)
                plt.figure(figsize=(8, 5))
                plt.plot(rounds, history["validation_0"]["logloss"],
                         label="Training subset log loss")
                plt.plot(rounds, history["validation_1"]["logloss"],
                         label="Internal validation log loss")
                plt.xlabel("Boosting round")
                plt.ylabel("Log loss")
                plt.title(f"XGBoost training/validation curve ({split_name})")
                plt.legend()
                plt.grid(alpha=0.25)
                plt.tight_layout()
                plt.savefig(out / f"xgboost_learning_curve_{split_name}.png", dpi=150)
                plt.close()

    pd.DataFrame(results).to_csv(out / "model_comparison_results.csv", index=False)
    pd.DataFrame(membership).to_csv(out / "split_membership.csv", index=False)
    print(f"Input: {args.csv}")
    print(f"Output directory: {out.resolve()}")
    print(f"Rows: {len(data)}; predictors: {len(FEATURES)}")
    print(f"Class counts: {y.value_counts().sort_index().to_dict()}")
    print("\nFinal test metrics (higher is better for all listed metrics):")
    cols = ["split", "model", "cv_best_average_precision", "test_average_precision",
            "test_roc_auc", "test_precision_positive", "test_recall_positive",
            "test_f1_positive", "test_accuracy"]
    print(pd.DataFrame(results)[cols].to_string(index=False))
    print("\nSaved results CSV, split membership CSV, and XGBoost learning curves.")


if __name__ == "__main__":
    main()
