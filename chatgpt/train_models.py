#!/usr/bin/env python
"""Train and compare Random Forest and XGBoost on cleaned binary-classification data.

Imputation is fitted inside each CV fold via Pipeline. Test sets are used only
for final metrics and post-fit permutation importance. XGBoost learning curves
use an internal validation subset drawn exclusively from the training set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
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
SHORT_LABELS = {
    "Pregnancies": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "Blood pressure",
    "SKIN_THICKNESS": "Skin thickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "Pedigree func",
    "Age": "Age",
}


def make_xgb(seed: int, n_jobs: int = 2, params: dict | None = None) -> XGBClassifier:
    base = dict(
        objective="binary:logistic", eval_metric="logloss",
        random_state=seed, n_jobs=n_jobs, tree_method="hist", verbosity=0,
    )
    if params:
        base.update(params)
    return XGBClassifier(**base)


def plot_confusion_grid(cm_records: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 3.95), layout="constrained")
    names = ["0 = Neg", "1 = Pos"]
    cells = [["TN", "FP"], ["FN", "TP"]]
    for ax, rec in zip(axes.ravel(), cm_records):
        cm = rec["cm"]
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks([0, 1], [f"Pred {n}" for n in names])
        ax.set_yticks([0, 1], [f"True {n}" for n in names])
        ax.tick_params(labelsize=9)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cells[i][j]}: {cm[i, j]}\n({pct[i, j]:.1%})",
                        ha="center", va="center", fontsize=10,
                        color="white" if pct[i, j] > 0.55 else "black")
        ax.set_title(f"{rec['model']} - {rec['split'].replace('_', '/')} split", fontsize=11)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_roc_pr(curve_records: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained")
    styles = {
        ("80_20", "RandomForest"): ("#315c7c", "-", "RF 80/20"),
        ("80_20", "XGBoost"): ("#c85a32", "-", "XGB 80/20"),
        ("70_30", "RandomForest"): ("#315c7c", "--", "RF 70/30"),
        ("70_30", "XGBoost"): ("#c85a32", "--", "XGB 70/30"),
    }
    for key, (y_true, y_prob) in curve_records.items():
        col, ls, label = styles[key]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{label} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        axes[1].plot(rec, prec, color=col, ls=ls, lw=1.8, label=f"{label} (AP={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], color="grey", ls=":", lw=1, label="Random (0.500)")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    pos_rate = np.mean([y_true.mean() for y_true, _ in curve_records.values()])
    axes[1].axhline(pos_rate, color="grey", ls=":", lw=1, label=f"Baseline ({pos_rate:.3f})")
    axes[1].set(xlabel="Positive-class recall", ylabel="Positive-class precision",
                title="Precision–recall curves")
    axes[1].legend(fontsize=8.5, loc="lower left")
    axes[1].grid(alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> None:
    sub = imp_df[imp_df["split"] == "80_20"].copy()
    piv = sub.pivot(index="feature", columns="model", values="importance_mean")
    err = sub.pivot(index="feature", columns="model", values="importance_std")
    order = piv.mean(axis=1).sort_values(ascending=True).index
    y = np.arange(len(order))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh(y - h / 2, piv.loc[order, "RandomForest"], xerr=err.loc[order, "RandomForest"],
            height=h, color="#315c7c", label="Random Forest", capsize=3)
    ax.barh(y + h / 2, piv.loc[order, "XGBoost"], xerr=err.loc[order, "XGBoost"],
            height=h, color="#c85a32", label="XGBoost", capsize=3)
    ax.axvline(0, color="grey", lw=0.9)
    ax.set_yticks(y, [SHORT_LABELS.get(f, f) for f in order])
    ax.set_xlabel("Permutation importance (drop in Average Precision, 80/20 test)")
    ax.set_title("Input feature importance (mean +/- SD across 20 test permutations)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="cleaned_data.csv",
                        help="Input cleaned CSV (default: cleaned_data.csv)")
    parser.add_argument("--output-dir", default="model_outputs",
                        help="Directory for results, split IDs and plots (default: model_outputs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=2,
                        help="Threads per estimator fit (GridSearchCV runs sequentially to avoid XGBoost contention)")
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
    cm_records = []
    curve_records = {}
    imp_rows = []
    cv_folds = args.cv_folds

    rf_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(random_state=args.seed, n_jobs=-1,
                                         class_weight="balanced")),
    ])
    rf_grid = {
        "model__n_estimators": [250, 500],
        "model__max_depth": [None, 8],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": ["sqrt", 0.5],
    }
    xgb_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", make_xgb(args.seed, n_jobs=args.n_jobs)),
    ])
    xgb_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [2, 3],
        "model__learning_rate": [0.05],
        "model__subsample": [0.8, 1.0],
        "model__reg_lambda": [1.0, 5.0],
        "model__scale_pos_weight": [1.0, 1.87],
    }

    for split_name, test_size in split_specs:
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
            print(f"[{split_name}] Tuning {model_name}...", flush=True)
            # Keep outer GridSearchCV single-threaded (n_jobs=1) and error_score='raise'
            # to avoid Windows OpenMP/XGBoost nested-parallelism failures.
            search = GridSearchCV(
                pipe, grid, scoring="average_precision", cv=cv,
                n_jobs=1, refit=True, return_train_score=False, error_score="raise",
            )
            search.fit(X_train, y_train)
            print(f"[{split_name}] {model_name} best CV AP = {search.best_score_:.4f} | {search.best_params_}", flush=True)
            best = search.best_estimator_
            pred = best.predict(X_test)
            prob = best.predict_proba(X_test)[:, 1]
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            cm_records.append({"split": split_name, "model": model_name, "cm": cm})
            curve_records[(split_name, model_name)] = (y_test.to_numpy(), prob)

            perm = permutation_importance(
                best, X_test, y_test, scoring="average_precision",
                n_repeats=20, random_state=args.seed, n_jobs=1,
            )
            for feat, m_imp, s_imp in zip(FEATURES, perm.importances_mean, perm.importances_std):
                imp_rows.append({
                    "split": split_name, "model": model_name, "feature": feat,
                    "importance_mean": float(m_imp), "importance_std": float(s_imp),
                })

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
                inner_tr, inner_val = train_test_split(
                    np.arange(len(X_train)), test_size=0.20,
                    random_state=args.seed, stratify=y_train,
                )
                imputer = SimpleImputer(strategy="median")
                X_inner_tr = imputer.fit_transform(X_train.iloc[inner_tr])
                X_inner_val = imputer.transform(X_train.iloc[inner_val])
                best_xgb_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                curve_model = make_xgb(args.seed, n_jobs=args.n_jobs, params=best_xgb_params)
                curve_model.fit(
                    X_inner_tr, y_train.iloc[inner_tr],
                    eval_set=[(X_inner_tr, y_train.iloc[inner_tr]),
                              (X_inner_val, y_train.iloc[inner_val])],
                    verbose=False,
                )
                history = curve_model.evals_result()
                tr_ll = history["validation_0"]["logloss"]
                va_ll = history["validation_1"]["logloss"]
                rounds = np.arange(1, len(tr_ll) + 1)
                best_round = int(np.argmin(va_ll)) + 1
                best_loss = float(np.min(va_ll))

                plt.figure(figsize=(8, 4.8))
                plt.plot(rounds, tr_ll, color="#315c7c", label="Training subset log loss")
                plt.plot(rounds, va_ll, color="#c85a32", label="Internal validation log loss")
                plt.axvline(best_round, color="grey", ls="--", lw=1.1,
                            label=f"Min validation loss: round {best_round} ({best_loss:.3f})")
                plt.xlabel("Boosting round")
                plt.ylabel("Log loss")
                plt.title(f"XGBoost training/validation curve ({split_name.replace('_', '/')})")
                plt.legend()
                plt.grid(alpha=0.25)
                plt.tight_layout()
                plt.savefig(out / f"xgboost_learning_curve_{split_name}.png", dpi=180)
                plt.close()

    imp_df = pd.DataFrame(imp_rows)
    pd.DataFrame(results).to_csv(out / "model_comparison_results.csv", index=False)
    pd.DataFrame(membership).to_csv(out / "split_membership.csv", index=False)
    imp_df.to_csv(out / "feature_importance.csv", index=False)

    plot_confusion_grid(cm_records, out / "confusion_matrices.png")
    plot_roc_pr(curve_records, out / "roc_pr_curves.png")
    plot_feature_importance(imp_df, out / "feature_importance.png")

    print(f"Input: {args.csv}")
    print(f"Output directory: {out.resolve()}")
    print(f"Rows: {len(data)}; predictors: {len(FEATURES)}")
    print(f"Class counts: {y.value_counts().sort_index().to_dict()}")
    print("\nFinal test metrics (higher is better for all listed metrics):")
    cols = ["split", "model", "cv_best_average_precision", "test_average_precision",
            "test_roc_auc", "test_precision_positive", "test_recall_positive",
            "test_f1_positive", "test_accuracy"]
    print(pd.DataFrame(results)[cols].to_string(index=False))
    print("\nSaved results CSV, split membership CSV, feature importance, confusion matrices, ROC/PR curves, and learning curves.")


if __name__ == "__main__":
    main()
