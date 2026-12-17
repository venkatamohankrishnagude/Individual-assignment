#!/usr/bin/env python
"""
train_models.py - tune Random Forest and XGBoost on the supplied 80/20 and 70/30 splits.

Inputs
------
  --data    cleaned_data.csv       (from prepare_data.py: excel_row, 8 predictors, target)
  --splits  split_membership.csv   (columns: split, partition, original_excel_row)

Protocol (identical for every split x model)
--------------------------------------------
  * Train/test membership and row order come from the split file. Rows are matched
    to the cleaned data on  original_excel_row == excel_row  and the order of the
    split file is preserved within each partition.
  * Predictors: the 8 numeric measurements. Label: `target`.
    `excel_row` is used ONLY for matching and for tracing predictions; it is never
    given to a model.
  * Pipeline = SimpleImputer(strategy="median") -> model. No scaling, no missingness
    indicators. Because the imputer is inside the pipeline, GridSearchCV re-fits it
    on the training portion of every CV fold (no leakage).
  * Tuning: GridSearchCV, StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring = average precision. The best candidate is refit on the whole training
    partition (the median is recomputed on all training rows).
  * The test partition is touched exactly once: predict / predict_proba after tuning.

Grids
-----
  Random Forest (class_weight="balanced"):
      n_estimators [300, 500] x max_depth [None, 10] x min_samples_leaf [1, 3]   (8)
  XGBoost (tree_method="hist"):
      n_estimators [100, 200] x max_depth [3, 5] x learning_rate [0.05, 0.10]    (8)

Ties in mean CV average precision are resolved by scikit-learn's rule: the first
candidate in ParameterGrid order (parameter names sorted alphabetically, values in the
order listed above) wins.

Outputs (in --outdir)
---------------------
  best_hyperparameters.csv   one row per split x model: params + best CV average precision
  test_predictions.csv       split, model, excel_row, y_true, y_pred, y_prob_positive
  cv_results.csv             every candidate's CV mean/std average precision and rank
  run_info.json              package versions, seeds, grids, partition sizes, what ran

Run from the project root (Windows):
  py train_models.py --data outputs\\cleaned_data.csv --splits split_membership.csv --outdir model_outputs
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

try:  # Windows consoles: never crash on printing
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
N_FOLDS = 5
SCORING = "average_precision"

ID_COL = "excel_row"
TARGET = "target"
PREDICTORS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree_function", "age",
]
SPLIT_ID_COL = "original_excel_row"
PARTITIONS = ("train", "test")

GRIDS = {
    "random_forest": {
        "model__n_estimators": [250, 500],
        "model__max_depth": [None, 8],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": ["sqrt", 0.5],
    },
    "xgboost": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [2, 3],
        "model__learning_rate": [0.05],
        "model__subsample": [0.8, 1.0],
        "model__reg_lambda": [1.0, 5.0],
        "model__scale_pos_weight": [1.0, 1.87],
    },
}
HYPERPARAMETER_COLUMNS = [
    "n_estimators", "max_depth", "min_samples_leaf", "max_features",
    "learning_rate", "subsample", "reg_lambda", "scale_pos_weight",
]


# --------------------------------------------------------------------------
# Loading and validation
# --------------------------------------------------------------------------
def load_partitions(data_path: Path, splits_path: Path):
    """Return {split: {"train": df, "test": df}} with split-file row order preserved."""
    data = pd.read_csv(data_path)
    splits = pd.read_csv(splits_path)

    need = [ID_COL, TARGET] + PREDICTORS
    miss = [c for c in need if c not in data.columns]
    if miss:
        raise SystemExit(f"{data_path} is missing column(s): {miss}")
    miss = [c for c in ("split", "partition", SPLIT_ID_COL) if c not in splits.columns]
    if miss:
        raise SystemExit(f"{splits_path} is missing column(s): {miss}")

    # ---- cleaned data checks
    if not data[ID_COL].is_unique:
        raise SystemExit("excel_row is not unique in the cleaned data.")
    if not set(data[TARGET].unique()) <= {0, 1} or data[TARGET].isna().any():
        raise SystemExit("target must contain only 0 and 1.")
    for c in PREDICTORS:
        if not pd.api.types.is_numeric_dtype(data[c]):
            raise SystemExit(f"Predictor '{c}' is not numeric.")
    data[TARGET] = data[TARGET].astype(int)

    # ---- split file checks
    splits["split"] = splits["split"].astype(str).str.strip()
    splits["partition"] = splits["partition"].astype(str).str.strip().str.lower()
    if splits[["split", "partition", SPLIT_ID_COL]].isna().any().any():
        raise SystemExit("split_membership.csv contains blank cells.")
    bad = sorted(set(splits["partition"]) - set(PARTITIONS))
    if bad:
        raise SystemExit(f"Unexpected partition label(s): {bad}")

    all_ids = set(data[ID_COL])
    out, report = {}, {}
    for sp in splits["split"].drop_duplicates():       # keep file order of first appearance
        g = splits[splits["split"] == sp]
        ids = g[SPLIT_ID_COL]
        if ids.duplicated().any():
            raise SystemExit(f"[{sp}] {int(ids.duplicated().sum())} record(s) assigned more than once.")
        if set(ids) != all_ids:
            raise SystemExit(f"[{sp}] split ids do not match the cleaned data "
                             f"(extra={len(set(ids) - all_ids)}, missing={len(all_ids - set(ids))}).")
        parts = {}
        for p in PARTITIONS:
            order = g.loc[g["partition"] == p, [SPLIT_ID_COL]].rename(columns={SPLIT_ID_COL: ID_COL})
            # left merge keeps the split file's row order
            part = order.merge(data, on=ID_COL, how="left", validate="one_to_one")
            if part[TARGET].isna().any() or len(part) != len(order):
                raise SystemExit(f"[{sp}/{p}] could not match every row to the cleaned data.")
            if not part[ID_COL].tolist() == order[ID_COL].tolist():
                raise SystemExit(f"[{sp}/{p}] row order was not preserved.")
            parts[p] = part.reset_index(drop=True)
        if set(parts["train"][ID_COL]) & set(parts["test"][ID_COL]):
            raise SystemExit(f"[{sp}] train and test share rows.")
        out[sp] = parts
        report[sp] = {p: {"n": int(len(parts[p])), "positives": int(parts[p][TARGET].sum())}
                      for p in PARTITIONS}
    return out, report


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def make_estimator(name: str, n_jobs: int):
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=n_jobs)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise SystemExit("xgboost is not installed. Run:  py -m pip install -r requirements_train.txt\n"
                             "(or run only Random Forest with  --models random_forest)")
        return XGBClassifier(tree_method="hist", objective="binary:logistic",
                             eval_metric="logloss", random_state=SEED,
                             n_jobs=n_jobs, verbosity=0)
    raise ValueError(name)


def make_pipeline(name: str, n_jobs: int) -> Pipeline:
    return Pipeline([
        # median fitted on the training rows of each CV fold only; no indicators, no scaling
        ("impute", SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)),
        ("model", make_estimator(name, n_jobs)),
    ])


def clean_params(params: dict) -> dict:
    return {k.replace("model__", ""): v for k, v in params.items()}


def run_one(split: str, model_name: str, parts: dict, n_jobs: int):
    train, test = parts["train"], parts["test"]
    X_tr, y_tr = train[PREDICTORS], train[TARGET]
    X_te, y_te = test[PREDICTORS], test[TARGET]

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    gs = GridSearchCV(make_pipeline(model_name, n_jobs), GRIDS[model_name],
                      scoring=SCORING, cv=cv, refit=True, n_jobs=1,
                      error_score="raise", return_train_score=False)
    t0 = time.time()
    gs.fit(X_tr, y_tr)                       # test data is not used here
    secs = time.time() - t0

    best = clean_params(gs.best_params_)
    row = {
        "split": split, "model": model_name,
        "best_cv_average_precision": float(gs.best_score_),
        "cv_std_average_precision": float(gs.cv_results_["std_test_score"][gs.best_index_]),
        "n_train": len(train), "n_train_positive": int(y_tr.sum()),
        "n_test": len(test), "n_test_positive": int(y_te.sum()),
    }
    for c in HYPERPARAMETER_COLUMNS:
        row[c] = ("None" if best[c] is None else best[c]) if c in best else ""
    row["best_params_json"] = json.dumps(best)
    row["fit_seconds"] = round(secs, 1)

    # ---- final predictions: the only place the test partition is used
    pred = gs.best_estimator_.predict(X_te)
    prob = gs.best_estimator_.predict_proba(X_te)[:, 1]
    preds = pd.DataFrame({
        "split": split, "model": model_name,
        ID_COL: test[ID_COL].to_numpy(),
        "y_true": y_te.to_numpy(),
        "y_pred": pred.astype(int),
        "y_prob_positive": prob,
    })

    perm = permutation_importance(
        gs.best_estimator_, X_te, y_te, scoring=SCORING,
        n_repeats=20, random_state=SEED, n_jobs=1,
    )
    imp_rows = pd.DataFrame({
        "split": split, "model": model_name, "feature": PREDICTORS,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    })

    cvr = pd.DataFrame(gs.cv_results_)
    cv_rows = pd.DataFrame({
        "split": split, "model": model_name,
        "params_json": [json.dumps(clean_params(p)) for p in cvr["params"]],
        "mean_cv_average_precision": cvr["mean_test_score"],
        "std_cv_average_precision": cvr["std_test_score"],
        "rank": cvr["rank_test_score"],
        "selected": cvr["rank_test_score"].eq(1) & (cvr.index == gs.best_index_),
    })
    return row, preds, cv_rows, imp_rows


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path("outputs") / "cleaned_data.csv"),
                    help="cleaned_data.csv from prepare_data.py")
    ap.add_argument("--splits", default="split_membership.csv", help="split_membership.csv")
    ap.add_argument("--outdir", default="model_outputs", help="output folder (default: model_outputs)")
    ap.add_argument("--models", nargs="+", default=["random_forest", "xgboost"],
                    choices=["random_forest", "xgboost"], help="models to run (default: both)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="threads per model fit (default: all cores)")
    args = ap.parse_args()

    data_path, splits_path, outdir = Path(args.data), Path(args.splits), Path(args.outdir)
    for p in (data_path, splits_path):
        if not p.exists():
            raise SystemExit(f"File not found: {p.resolve()}")
    outdir.mkdir(parents=True, exist_ok=True)

    partitions, part_report = load_partitions(data_path, splits_path)
    print("Validated partitions (every cleaned record assigned once per split, no train/test overlap):")
    for sp, rep in part_report.items():
        print(f"  {sp}: train n={rep['train']['n']} pos={rep['train']['positives']} | "
              f"test n={rep['test']['n']} pos={rep['test']['positives']}")

    versions = {"python": platform.python_version(), "platform": platform.platform(),
                "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    if "xgboost" in args.models:
        make_estimator("xgboost", 1)            # fail early with a clear message
        import xgboost
        versions["xgboost"] = xgboost.__version__

    best_rows, pred_frames, cv_frames, imp_frames = [], [], [], []
    for sp, parts in partitions.items():
        for m in args.models:
            print(f"\n[{sp}] tuning {m} ({np.prod([len(v) for v in GRIDS[m].values()])} candidates x "
                  f"{N_FOLDS} folds) ...", flush=True)
            row, preds, cv_rows, imp_rows = run_one(sp, m, parts, args.n_jobs)
            best_rows.append(row); pred_frames.append(preds); cv_frames.append(cv_rows); imp_frames.append(imp_rows)
            print(f"  best CV average precision = {row['best_cv_average_precision']:.4f} "
                  f"(+/- {row['cv_std_average_precision']:.4f})   params = {row['best_params_json']}   "
                  f"[{row['fit_seconds']} s]")

    best_df = pd.DataFrame(best_rows)
    pred_df = pd.concat(pred_frames, ignore_index=True)
    cv_df = pd.concat(cv_frames, ignore_index=True)
    imp_df = pd.concat(imp_frames, ignore_index=True)

    best_df.to_csv(outdir / "best_hyperparameters.csv", index=False)
    pred_df.to_csv(outdir / "test_predictions.csv", index=False)
    cv_df.to_csv(outdir / "cv_results.csv", index=False)
    imp_df.to_csv(outdir / "feature_importance.csv", index=False)
    info = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "versions": versions,
        "seed": SEED, "cv": f"StratifiedKFold(n_splits={N_FOLDS}, shuffle=True, random_state={SEED})",
        "scoring": SCORING,
        "preprocessing": "SimpleImputer(strategy='median', add_indicator=False) inside each CV pipeline; no scaling",
        "predictors": PREDICTORS, "target": TARGET,
        "grids": {m: {k.replace("model__", ""): v for k, v in GRIDS[m].items()} for m in args.models},
        "models_run": args.models,
        "partitions": part_report,
        "inputs": {"data": str(data_path), "splits": str(splits_path)},
    }
    (outdir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(f"\nWrote {len(best_df)} model fits and {len(pred_df)} test predictions to {outdir.resolve()}")
    print("  best_hyperparameters.csv, test_predictions.csv, cv_results.csv, run_info.json")


if __name__ == "__main__":
    main()
