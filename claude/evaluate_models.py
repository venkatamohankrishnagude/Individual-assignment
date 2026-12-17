#!/usr/bin/env python
"""
evaluate_models.py - final test metrics, confusion matrices and XGBoost learning curves.

Inputs
------
  --predictions      test_predictions.csv       (split, model, excel_row, y_true, y_pred, y_prob_positive)
  --hyperparameters  best_hyperparameters.csv   (selected hyperparameters per split x model)
  --data             cleaned_data.csv           (used ONLY by the learning curves + integrity checks)
  --splits           split_membership.csv       (used ONLY by the learning curves + integrity checks)

What it does
------------
1. Integrity checks: saved test rows match the split file (same ids, same order) and the
   cleaned labels.
2. Test metrics from the SAVED predictions (nothing is re-fitted):
     average precision and ROC AUC from y_prob_positive;
     precision, recall, F1 (positive class = 1) and accuracy from the saved y_pred
     (the 0.5 threshold used when the predictions were generated).
   -> test_results.csv  (one row per model x split; four rows for a complete run)
   -> test_results_shared_records.csv  (supplementary: both splits scored on the test
      records they have in common, see the note printed at the end)
3. One labelled confusion-matrix PNG per model x split.
4. One learning curve per XGBoost model x split, using the selected hyperparameters:
     * a stratified 20% internal validation subset is drawn from that split's TRAINING
       records (random_state=42);
     * the median imputer is fitted on the internal training subset only;
     * training and validation log loss are plotted by boosting round.
   Test records are never read for the learning curves. The curve is a diagnostic refit on
   80% of the training records; it is not the model that produced the saved predictions.

Run from the project root (Windows):
  py evaluate_models.py --predictions model_outputs\\test_predictions.csv ^
      --hyperparameters model_outputs\\best_hyperparameters.csv ^
      --data outputs\\cleaned_data.csv --splits split_membership.csv --outdir evaluation_outputs
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SEED = 42
VAL_FRACTION = 0.20
ID_COL, TARGET = "excel_row", "target"
PREDICTORS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
              "insulin", "bmi", "diabetes_pedigree_function", "age"]
MODEL_ORDER = {"random_forest": 0, "xgboost": 1}
MODEL_LABEL = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
SPLIT_LABEL = {"80_20": "80/20 split", "70_30": "70/30 split"}
EXPECTED = [(s, m) for s in ("80_20", "70_30") for m in ("random_forest", "xgboost")]


# --------------------------------------------------------------------------
def load_inputs(args):
    paths = {"predictions": args.predictions, "hyperparameters": args.hyperparameters,
             "data": args.data, "splits": args.splits}
    for k, v in paths.items():
        if not Path(v).exists():
            raise SystemExit(f"File not found ({k}): {Path(v).resolve()}")
    pred = pd.read_csv(args.predictions)
    hp = pd.read_csv(args.hyperparameters)
    data = pd.read_csv(args.data)
    splits = pd.read_csv(args.splits)

    need = {"split", "model", ID_COL, "y_true", "y_pred", "y_prob_positive"}
    if need - set(pred.columns):
        raise SystemExit(f"predictions file is missing: {sorted(need - set(pred.columns))}")
    if pred[list(need)].isna().any().any():
        raise SystemExit("predictions file contains blank values.")
    if not set(pred["y_true"]) <= {0, 1} or not set(pred["y_pred"]) <= {0, 1}:
        raise SystemExit("y_true / y_pred must contain only 0 and 1.")
    if not pred["y_prob_positive"].between(0, 1).all():
        raise SystemExit("y_prob_positive must lie in [0, 1].")
    splits["split"] = splits["split"].astype(str).str.strip()
    splits["partition"] = splits["partition"].astype(str).str.strip().str.lower()

    # integrity: saved test rows == split file's test rows (same ids, same order) + same labels
    lab = data.set_index(ID_COL)[TARGET]
    for (sp, m), g in pred.groupby(["split", "model"], sort=False):
        want = splits[(splits["split"] == sp) & (splits["partition"] == "test")]["original_excel_row"].tolist()
        if g[ID_COL].tolist() != want:
            raise SystemExit(f"[{sp}/{m}] saved test ids differ from the split file's test partition/order.")
        if not (g["y_true"].to_numpy() == lab.loc[g[ID_COL]].to_numpy()).all():
            raise SystemExit(f"[{sp}/{m}] y_true does not match the cleaned target.")
    return pred, hp, data, splits


def metrics_for(g: pd.DataFrame) -> dict:
    y, p, yh = g["y_true"].to_numpy(), g["y_prob_positive"].to_numpy(), g["y_pred"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {
        "n_test": len(g), "n_test_positive": int(y.sum()),
        "test_average_precision": average_precision_score(y, p),
        "test_roc_auc": roc_auc_score(y, p),
        "precision_positive": precision_score(y, yh, pos_label=1, zero_division=0),
        "recall_positive": recall_score(y, yh, pos_label=1, zero_division=0),
        "f1_positive": f1_score(y, yh, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y, yh),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def build_results(pred: pd.DataFrame, subset_ids=None) -> pd.DataFrame:
    rows = []
    for (sp, m), g in pred.groupby(["split", "model"], sort=False):
        if subset_ids is not None:
            g = g[g[ID_COL].isin(subset_ids)]
        rows.append({"split": sp, "model": m, **metrics_for(g)})
    df = pd.DataFrame(rows)
    df["_o"] = df.apply(lambda r: (0 if r["split"] == "80_20" else 1, MODEL_ORDER.get(r["model"], 9)), axis=1)
    return df.sort_values("_o").drop(columns="_o").reset_index(drop=True)


# --------------------------------------------------------------------------
def plot_confusion(g: pd.DataFrame, sp: str, m: str, path: Path):
    cm = confusion_matrix(g["y_true"], g["y_pred"], labels=[0, 1])
    pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    names = ["0 = Negative", "1 = Positive"]
    ax.set_xticks([0, 1], [f"Predicted\n{n}" for n in names])
    ax.set_yticks([0, 1], [f"Actual\n{n}" for n in names])
    cells = [["True negatives", "False positives"], ["False negatives", "True positives"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i][j]}\n{cm[i, j]}\n({pct[i, j]:.1%} of actual {i})",
                    ha="center", va="center", fontsize=10,
                    color="white" if pct[i, j] > 0.55 else "black")
    ax.set_xlabel("Predicted label (threshold 0.5)")
    ax.set_ylabel("Actual label")
    ax.set_title(f"{MODEL_LABEL.get(m, m)} - {SPLIT_LABEL.get(sp, sp)}\n"
                 f"Test confusion matrix (n = {cm.sum()}, positives = {cm[1].sum()})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of actual class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def xgb_learning_curve(sp: str, hp_row: pd.Series, data, splits, n_jobs: int):
    """Train/validation log loss by boosting round. Uses TRAINING records of the split only."""
    from xgboost import XGBClassifier

    train_ids = splits[(splits["split"] == sp) & (splits["partition"] == "train")]["original_excel_row"]
    test_ids = splits[(splits["split"] == sp) & (splits["partition"] == "test")]["original_excel_row"]
    train = (train_ids.rename(ID_COL).to_frame().merge(data, on=ID_COL, how="left", validate="one_to_one"))
    assert not set(train[ID_COL]) & set(test_ids), "test records leaked into the training frame"
    assert len(train) == int(hp_row["n_train"]), "training size differs from best_hyperparameters.csv"

    X, y = train[PREDICTORS], train[TARGET].astype(int)
    X_in, X_val, y_in, y_val = train_test_split(X, y, test_size=VAL_FRACTION,
                                                stratify=y, random_state=SEED)
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X_in)   # internal-train only
    X_in_i, X_val_i = imp.transform(X_in), imp.transform(X_val)

    params = json.loads(hp_row["best_params_json"])
    model = XGBClassifier(
        tree_method="hist", objective="binary:logistic", eval_metric="logloss",
        n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params.get("subsample", 1.0)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        scale_pos_weight=float(params.get("scale_pos_weight", 1.0)),
        random_state=SEED, n_jobs=n_jobs, verbosity=0,
    )
    model.fit(X_in_i, y_in, eval_set=[(X_in_i, y_in), (X_val_i, y_val)], verbose=False)
    ev = model.evals_result()
    tr_ll, va_ll = ev["validation_0"]["logloss"], ev["validation_1"]["logloss"]
    curve = pd.DataFrame({"split": sp, "boosting_round": np.arange(1, len(tr_ll) + 1),
                          "train_logloss": tr_ll, "validation_logloss": va_ll})
    info = {"n_internal_train": len(X_in), "n_internal_val": len(X_val),
            "n_internal_val_positive": int(y_val.sum()), "params": params}
    return curve, info


def plot_learning_curve(curve: pd.DataFrame, info: dict, sp: str, path: Path):
    best = int(curve["validation_logloss"].idxmin())
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.plot(curve["boosting_round"], curve["train_logloss"], label="Training (internal 80%)", color="#4C78A8")
    ax.plot(curve["boosting_round"], curve["validation_logloss"], label="Validation (internal 20%)", color="#E4572E")
    ax.axvline(curve.loc[best, "boosting_round"], color="grey", ls="--", lw=1,
               label=f"Lowest validation loss: round {int(curve.loc[best, 'boosting_round'])} "
                     f"({curve.loc[best, 'validation_logloss']:.3f})")
    p = info["params"]
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("Log loss")
    ax.set_title(f"XGBoost learning curve - {SPLIT_LABEL.get(sp, sp)}\n"
                 f"depth {p['max_depth']}, learning rate {p['learning_rate']}, {p['n_estimators']} rounds; "
                 f"train n={info['n_internal_train']}, validation n={info['n_internal_val']}", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_grid(pred: pd.DataFrame, path: Path):
    combos = [(sp, m) for sp in ("80_20", "70_30") for m in ("random_forest", "xgboost")]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.2))
    names = ["0 = Neg", "1 = Pos"]
    cells = [["TN", "FP"], ["FN", "TP"]]
    for ax, (sp, m) in zip(axes.ravel(), combos):
        g = pred[(pred["split"] == sp) & (pred["model"] == m)]
        if g.empty:
            ax.set_visible(False)
            continue
        cm = confusion_matrix(g["y_true"], g["y_pred"], labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([0, 1], [f"Pred {n}" for n in names], fontsize=9)
        ax.set_yticks([0, 1], [f"True {n}" for n in names], fontsize=9)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cells[i][j]}: {cm[i, j]}\n({pct[i, j]:.1%})",
                        ha="center", va="center", fontsize=9.5,
                        color="white" if pct[i, j] > 0.55 else "black")
        ax.set_title(f"{MODEL_LABEL.get(m, m)} ({SPLIT_LABEL.get(sp, sp)})", fontsize=10.5)
    fig.suptitle("Held-out test confusion matrices (threshold 0.5)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_roc_pr(pred: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    styles = {
        ("80_20", "random_forest"): ("#4C78A8", "-", "RF 80/20"),
        ("80_20", "xgboost"): ("#E4572E", "-", "XGB 80/20"),
        ("70_30", "random_forest"): ("#4C78A8", "--", "RF 70/30"),
        ("70_30", "xgboost"): ("#E4572E", "--", "XGB 70/30"),
    }
    for (sp, m), (col, ls, label) in styles.items():
        g = pred[(pred["split"] == sp) & (pred["model"] == m)]
        if g.empty:
            continue
        y, p = g["y_true"].to_numpy(), g["y_prob_positive"].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=col, ls=ls, lw=1.7,
                     label=f"{label} (AUC={roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, color=col, ls=ls, lw=1.7,
                     label=f"{label} (AP={average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], color="grey", ls=":", lw=1, label="Chance (0.500)")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)
    pos_rate = float(pred["y_true"].mean())
    axes[1].axhline(pos_rate, color="grey", ls=":", lw=1, label=f"Baseline ({pos_rate:.3f})")
    axes[1].set(xlabel="Recall (positive)", ylabel="Precision (positive)", title="Precision-Recall curves")
    axes[1].legend(fontsize=8.5, loc="lower left")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_learning_curves_combined(curves: list[pd.DataFrame], curve_info: dict, path: Path):
    fig, axes = plt.subplots(1, len(curves), figsize=(9.6, 3.8), sharey=True)
    if len(curves) == 1:
        axes = [axes]
    for ax, curve in zip(axes, curves):
        sp = curve["split"].iloc[0]
        best = int(curve["validation_logloss"].idxmin())
        best_r = int(curve.loc[best, "boosting_round"])
        best_l = float(curve.loc[best, "validation_logloss"])
        ax.plot(curve["boosting_round"], curve["train_logloss"], label="Train (internal 80%)", color="#4C78A8")
        ax.plot(curve["boosting_round"], curve["validation_logloss"], label="Validation (internal 20%)", color="#E4572E")
        ax.axvline(best_r, color="grey", ls="--", lw=1,
                   label=f"Min val: r={best_r} ({best_l:.3f})")
        p = curve_info[sp]["params"]
        ax.set_title(f"{SPLIT_LABEL.get(sp, sp)} (depth {p['max_depth']}, lr {p['learning_rate']})", fontsize=10)
        ax.set_xlabel("Boosting round")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Log loss")
    fig.suptitle("XGBoost log loss across boosting rounds (training partition only)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_feature_importance(imp_path: Path, out_path: Path):
    pretty = {
        "pregnancies": "Pregnancies", "glucose": "Glucose",
        "blood_pressure": "Blood pressure", "skin_thickness": "Skin thickness",
        "insulin": "Insulin", "bmi": "BMI",
        "diabetes_pedigree_function": "Pedigree func", "age": "Age",
    }
    imp = pd.read_csv(imp_path)
    sub = imp[imp["split"] == "80_20"].copy()
    piv = sub.pivot(index="feature", columns="model", values="importance_mean")
    err = sub.pivot(index="feature", columns="model", values="importance_std")
    order = piv.mean(axis=1).sort_values(ascending=True).index
    y = np.arange(len(order))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    if "random_forest" in piv.columns:
        ax.barh(y - h / 2, piv.loc[order, "random_forest"], xerr=err.loc[order, "random_forest"],
                height=h, color="#4C78A8", label="Random Forest", capsize=3)
    if "xgboost" in piv.columns:
        ax.barh(y + h / 2, piv.loc[order, "xgboost"], xerr=err.loc[order, "xgboost"],
                height=h, color="#E4572E", label="XGBoost", capsize=3)
    ax.axvline(0, color="grey", lw=0.9)
    ax.set_yticks(y, [pretty.get(f, f) for f in order])
    ax.set_xlabel("Permutation importance (drop in Average Precision, 80/20 test)")
    ax.set_title("Permutation feature importance (mean +/- SD, 20 repeats)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=str(Path("model_outputs") / "test_predictions.csv"))
    ap.add_argument("--hyperparameters", default=str(Path("model_outputs") / "best_hyperparameters.csv"))
    ap.add_argument("--data", default=str(Path("outputs") / "cleaned_data.csv"))
    ap.add_argument("--splits", default="split_membership.csv")
    ap.add_argument("--outdir", default="evaluation_outputs")
    ap.add_argument("--feature-importance", default=None,
                    help="Optional feature_importance.csv (defaults to sibling of --predictions if present)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pred, hp, data, splits = load_inputs(args)

    present = set(map(tuple, pred[["split", "model"]].drop_duplicates().to_numpy()))
    missing = [c for c in EXPECTED if c not in present]
    if missing:
        print("WARNING: the predictions file is incomplete. Missing split/model combination(s): "
              + ", ".join(f"{s}/{m}" for s, m in missing)
              + "\n         The results table will have fewer than four rows until you re-run "
                "train_models.py for all models.\n", flush=True)

    # ---- 1. metrics
    res = build_results(pred)
    res.to_csv(out / "test_results.csv", index=False)

    # supplementary: shared test records
    shared_note = None
    test_sets = {sp: set(g[ID_COL]) for sp, g in pred.groupby("split")}
    if len(test_sets) == 2:
        a, b = test_sets.values()
        shared = a & b
        build_results(pred, shared).to_csv(out / "test_results_shared_records.csv", index=False)
        shared_note = {"shared_test_records": len(shared),
                       "subset_relationship": ("80_20 test is a subset of 70_30 test" if test_sets["80_20"] <= test_sets["70_30"]
                                               else "test sets overlap only partially")}

    # ---- 2. confusion matrices & ROC/PR curves
    for (sp, m), g in pred.groupby(["split", "model"], sort=False):
        plot_confusion(g, sp, m, out / f"confusion_matrix_{sp}_{m}.png")
    plot_confusion_grid(pred, out / "confusion_matrices_grid.png")
    plot_roc_pr(pred, out / "roc_pr_curves.png")

    imp_path = Path(args.feature_importance) if args.feature_importance else Path(args.predictions).parent / "feature_importance.csv"
    if imp_path.exists():
        plot_feature_importance(imp_path, out / "feature_importance.png")

    # ---- 3. XGBoost learning curves (training records only)
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    curves, curve_info = [], {}
    xgb_rows = hp[hp["model"] == "xgboost"]
    if len(xgb_rows):
        import xgboost
        versions["xgboost"] = xgboost.__version__
    for _, r in xgb_rows.iterrows():
        curve, info = xgb_learning_curve(r["split"], r, data, splits, args.n_jobs)
        plot_learning_curve(curve, info, r["split"], out / f"learning_curve_{r['split']}_xgboost.png")
        curves.append(curve); curve_info[r["split"]] = info
    if curves:
        pd.concat(curves).to_csv(out / "learning_curve_data.csv", index=False)
        plot_learning_curves_combined(curves, curve_info, out / "learning_curves_combined.png")
    else:
        print("NOTE: no XGBoost rows in the hyperparameters file, so no learning curves were drawn.\n")

    (out / "evaluation_info.json").write_text(json.dumps({
        "versions": versions, "seed": SEED, "validation_fraction": VAL_FRACTION,
        "combinations_evaluated": sorted(f"{s}/{m}" for s, m in present),
        "missing_combinations": [f"{s}/{m}" for s, m in missing],
        "shared_test_records": shared_note, "learning_curves": curve_info}, indent=2, default=str),
        encoding="utf-8")

    # ---- console summary
    show = res.copy()
    for c in ["test_average_precision", "test_roc_auc", "precision_positive", "recall_positive", "f1_positive", "accuracy"]:
        show[c] = show[c].round(4)
    print(show.drop(columns=["tn", "fp", "fn", "tp"]).to_string(index=False))
    if shared_note:
        print(f"\nSupplementary: {shared_note['shared_test_records']} test records are common to both splits "
              f"({shared_note['subset_relationship']}); see test_results_shared_records.csv.")
    print(f"\nWrote results, plots and logs to {out.resolve()}")


if __name__ == "__main__":
    main()
