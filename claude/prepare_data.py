#!/usr/bin/env python
"""
prepare_data.py - clean the MLNN binary-classification workbook.

What it does
------------
1. Finds the data sheet and the header row automatically (row 1 of the supplied
   workbook is blank; the header is on Excel row 2).
2. Standardises column names and the target (Positive/Pos/Yes/true/"1"/1 -> 1,
   Negative/Neg/No/false/"0"/0 -> 0).
3. Recovers numbers written as text: '"0.627"', '0,351', '28.1 kg/m2',
   '116 mg/dL', '70 mmHg', 'zero'.
4. Converts missing-value markers ('?', 'N/A', 'n/a', 'null', 'None', 'missing',
   '-999') to blank cells.
5. Drops exact duplicate records (after standardisation), keeping the first.
6. Blanks impossible predictor values (zeros in glucose / blood pressure / skin
   thickness / insulin / BMI, and out-of-range values such as Age = 500 or -25).
   Blanks are NOT imputed - that is left for the modelling step.
7. Keeps the original Excel row number in column `excel_row` and writes a
   cell-level change log.

Outputs (in --outdir, default "outputs")
----------------------------------------
  cleaned_data.csv        cleaned data (excel_row + 8 predictors + target)
  cleaning_log.csv        one line per changed cell / dropped row
  cleaning_report.txt     the printed report
  plots/01_class_balance.png
  plots/02_feature_distributions.png
  plots/03_correlation_heatmap.png

Run from the project root (Windows):
  py prepare_data.py
  py prepare_data.py --input "data\\MLNN_assignment_data_2026A.xlsx"
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

# Windows consoles can choke on non-ASCII characters; never crash on print.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
DEFAULT_INPUT = "MLNN_assignment_data_2026A.xlsx"

PREDICTORS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree_function", "age",
]
TARGET = "target"

# keyword (in the normalised header) -> clean column name
HEADER_KEYWORDS = [
    ("pregnan", "pregnancies"),
    ("gluc", "glucose"),
    ("pressure", "blood_pressure"),
    ("skin", "skin_thickness"),
    ("insulin", "insulin"),
    ("bmi", "bmi"),
    ("pedigree", "diabetes_pedigree_function"),
    ("age", "age"),
    ("outcome", TARGET),
    ("target", TARGET),
]

MISSING_MARKERS = {"", "?", "n/a", "na", "nan", "null", "none", "missing", "-", "--"}
SENTINELS = {-999.0, -9999.0}          # numeric codes that mean "missing"
WORD_NUMBERS = {"zero": 0.0}           # numbers written as words

TARGET_MAP = {
    "1": 1, "1.0": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1, "y": 1,
    "0": 0, "0.0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0, "n": 0,
}

# Columns where 0 is physiologically impossible, so 0 means "not measured".
# Pregnancies = 0 is genuine and is kept.  Edit this set if you disagree.
ZERO_MEANS_MISSING = {"glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"}

# Plausible (inclusive) ranges, applied AFTER zero handling.
PLAUSIBLE_RANGE = {
    "pregnancies": (0, 20),
    "glucose": (40, 500),            # mg/dL
    "blood_pressure": (20, 200),     # diastolic, mmHg
    "skin_thickness": (1, 100),      # mm
    "insulin": (1, 1000),            # mu U/ml
    "bmi": (10, 80),                 # kg/m2
    "diabetes_pedigree_function": (0.0, 5.0),
    "age": (18, 110),
}
INTEGER_COLUMNS = {"pregnancies", "glucose", "blood_pressure", "skin_thickness",
                   "insulin", "age"}

# "<number><optional unit>", e.g. "28.1 kg/m2", "116 mg/dL", "70 mmHg"
NUM_RE = re.compile(r"^([-+]?\d+(?:[.,]\d+)?|[-+]?[.,]\d+)\s*(?:[A-Za-z\u00b5\u03bc][A-Za-z\u00b5\u03bc/\u00b2\d ]*)?$")


# --------------------------------------------------------------------------
# Reading the workbook
# --------------------------------------------------------------------------
def normalise_header(text: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def map_header(text: object) -> str | None:
    key = normalise_header(text)
    for kw, name in HEADER_KEYWORDS:
        if kw in key:
            return name
    return None


def load_raw(path: Path, sheet: str | None):
    """Return (sheet_name, header_row, raw_df, info) with raw cell values untouched."""
    wb = openpyxl.load_workbook(path, data_only=True)
    if sheet is None:
        # choose the sheet holding the most non-empty cells
        sheet = max(wb.sheetnames,
                    key=lambda n: sum(c.value is not None for r in wb[n].iter_rows() for c in r))
    ws = wb[sheet]

    # header row = row (within the first 30) with the most non-empty text cells
    best_row, best_n = None, 0
    for r in ws.iter_rows(min_row=1, max_row=min(ws.max_row, 30)):
        n = sum(isinstance(c.value, str) and c.value.strip() != "" for c in r)
        if n > best_n:
            best_row, best_n = r[0].row, n
    if best_row is None or best_n < 5:
        raise SystemExit("Could not locate a header row.")

    header_cells = [c for c in ws[best_row] if c.value is not None]
    names, bad = {}, []
    for c in header_cells:
        m = map_header(c.value)
        if m is None:
            bad.append(repr(c.value))
        else:
            names[c.column] = m
    if bad:
        raise SystemExit(f"Unrecognised header(s): {', '.join(bad)}")
    missing_cols = [c for c in PREDICTORS + [TARGET] if c not in names.values()]
    if missing_cols:
        raise SystemExit(f"Expected column(s) not found: {missing_cols}")

    records, blank_rows = [], []
    for r in ws.iter_rows(min_row=best_row + 1):
        row_no = r[0].row
        vals = {names[c.column]: c.value for c in r if c.column in names}
        if all(v is None or (isinstance(v, str) and v.strip() == "") for v in vals.values()):
            blank_rows.append(row_no)
            continue
        vals["excel_row"] = row_no
        records.append(vals)

    raw = pd.DataFrame(records)[["excel_row"] + PREDICTORS + [TARGET]]
    info = {
        "sheet": sheet,
        "all_sheets": wb.sheetnames,
        "header_row": best_row,
        "original_headers": {names[c.column]: c.value for c in header_cells},
        "blank_rows": blank_rows,
        "first_data_row": int(raw["excel_row"].min()),
        "last_data_row": int(raw["excel_row"].max()),
    }
    return raw, info


# --------------------------------------------------------------------------
# Cell parsers
# --------------------------------------------------------------------------
def parse_number(value):
    """-> (float | nan, kind) with kind in
    clean | recovered | marker | unparseable."""
    if value is None:
        return np.nan, "marker"
    if isinstance(value, bool):
        return np.nan, "unparseable"
    if isinstance(value, (int, float)):
        v = float(value)
        if np.isnan(v):
            return np.nan, "marker"
        if v in SENTINELS:
            return np.nan, "marker"
        return v, "clean"

    text = str(value).strip().strip("\"'\u201c\u201d\u2018\u2019").strip()
    low = text.lower()
    if low in MISSING_MARKERS:
        return np.nan, "marker"
    if low in WORD_NUMBERS:
        return WORD_NUMBERS[low], "recovered"
    m = NUM_RE.match(text)
    if m:
        num = m.group(1).replace(",", ".")
        v = float(num)
        if v in SENTINELS:
            return np.nan, "marker"
        return v, "recovered"
    return np.nan, "unparseable"


def parse_target(value):
    """-> (0 | 1 | None, was_already_plain_int)"""
    if isinstance(value, bool):
        return int(value), False
    if isinstance(value, (int, float)) and not (isinstance(value, float) and np.isnan(value)):
        return (int(value), True) if value in (0, 1) else (None, False)
    key = str(value).strip().strip("\"'").strip().lower()
    return TARGET_MAP.get(key), False


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean(raw: pd.DataFrame):
    log = []  # dicts: excel_row, column, original, cleaned, action

    def add(row, col, orig, new, action):
        if hasattr(orig, "item"):          # numpy scalar -> plain Python value
            orig = orig.item()
        if isinstance(new, float) and not np.isnan(new) and new == int(new) and col != "diabetes_pedigree_function" and col != "bmi":
            new = int(new)
        log.append({"excel_row": int(row), "column": col, "original": repr(orig),
                    "cleaned": "" if new is None or (isinstance(new, float) and np.isnan(new)) else new,
                    "action": action})

    # ---- stage 1: parse numbers + standardise target -----------------------
    parsed = pd.DataFrame({"excel_row": raw["excel_row"]})
    for col in PREDICTORS:
        vals = []
        for row, orig in zip(raw["excel_row"], raw[col]):
            v, kind = parse_number(orig)
            vals.append(v)
            if kind == "recovered":
                add(row, col, orig, v, "text_to_number")
            elif kind == "marker":
                add(row, col, orig, None, "missing_marker_to_blank")
            elif kind == "unparseable":
                add(row, col, orig, None, "unparseable_text_to_blank")
        parsed[col] = vals

    tvals, unmapped = [], []
    for row, orig in zip(raw["excel_row"], raw[TARGET]):
        t, plain = parse_target(orig)
        tvals.append(t)
        if t is None:
            unmapped.append((int(row), orig))
        elif not plain:
            add(row, TARGET, orig, t, "target_standardised")
    parsed[TARGET] = tvals

    stats = {"rows_raw": len(raw), "unmapped_target": unmapped,
             "raw_target_labels": raw[TARGET].map(repr).value_counts().to_dict()}

    # rows whose target cannot be mapped are unusable for supervised learning
    bad_t = parsed[TARGET].isna()
    for row, orig in unmapped:
        log.append({"excel_row": row, "column": TARGET, "original": repr(orig),
                    "cleaned": "", "action": "ROW_DROPPED_unmapped_target"})
    parsed = parsed[~bad_t].copy()
    parsed[TARGET] = parsed[TARGET].astype(int)
    stats["class_counts_before_dedup"] = parsed[TARGET].value_counts().sort_index().to_dict()
    stats["rows_after_target_check"] = len(parsed)

    # ---- stage 2: exact duplicates (on recovered values, first kept) -------
    key_cols = PREDICTORS + [TARGET]
    raw_key = raw.astype(str).drop(columns="excel_row")
    raw_dupe_mask = raw_key.duplicated(keep="first")
    dup_mask = parsed.duplicated(subset=key_cols, keep="first")
    first_seen = {}
    dropped = []
    for idx, row in parsed.iterrows():
        k = tuple(row[key_cols].tolist())
        k = tuple("nan" if (isinstance(x, float) and np.isnan(x)) else x for x in k)
        if k in first_seen:
            dropped.append({"excel_row": int(row["excel_row"]),
                            "duplicate_of_excel_row": first_seen[k]})
        else:
            first_seen[k] = int(row["excel_row"])
    parsed = parsed[~dup_mask].copy()
    for d in dropped:
        log.append({"excel_row": d["excel_row"], "column": "(whole row)", "original": "",
                    "cleaned": "", "action": f"ROW_DROPPED_duplicate_of_row_{d['duplicate_of_excel_row']}"})
    stats["duplicates_dropped"] = dropped
    stats["duplicates_identical_in_raw_cells"] = int(raw_dupe_mask.sum())
    stats["rows_after_dedup"] = len(parsed)
    kept_rows = set(parsed["excel_row"])

    # ---- stage 3: impossible values -> blank -------------------------------
    reasons = {c: {"marker": 0, "unparseable": 0, "zero": 0, "range": 0, "non_integer": 0}
               for c in PREDICTORS}
    # marker / unparseable counts for kept rows only
    for rec in log:
        if rec["excel_row"] in kept_rows and rec["column"] in reasons:
            if rec["action"] == "missing_marker_to_blank":
                reasons[rec["column"]]["marker"] += 1
            elif rec["action"] == "unparseable_text_to_blank":
                reasons[rec["column"]]["unparseable"] += 1

    orig_lookup = raw.set_index("excel_row")
    for col in PREDICTORS:
        lo, hi = PLAUSIBLE_RANGE[col]
        for i in parsed.index:
            v = parsed.at[i, col]
            if np.isnan(v):
                continue
            row = int(parsed.at[i, "excel_row"])
            orig = orig_lookup.at[row, col]
            if col in ZERO_MEANS_MISSING and v == 0:
                parsed.at[i, col] = np.nan
                reasons[col]["zero"] += 1
                add(row, col, orig, None, "zero_means_missing_to_blank")
            elif v < lo or v > hi:
                parsed.at[i, col] = np.nan
                reasons[col]["range"] += 1
                add(row, col, orig, None, f"out_of_range_to_blank[{lo},{hi}]")
            elif col in INTEGER_COLUMNS and v != round(v):
                parsed.at[i, col] = np.nan
                reasons[col]["non_integer"] += 1
                add(row, col, orig, None, "non_integer_to_blank")

    # drop log lines that belong to dropped duplicate rows' cell edits
    log = [r for r in log if r["excel_row"] in kept_rows or r["action"].startswith("ROW_DROPPED")]

    for col in INTEGER_COLUMNS:
        parsed[col] = parsed[col].round().astype("Int64")
    parsed = parsed.sort_values("excel_row").reset_index(drop=True)
    stats["missing_reasons"] = reasons
    stats["class_counts_after"] = parsed[TARGET].value_counts().sort_index().to_dict()
    stats["rows_final"] = len(parsed)
    return parsed, pd.DataFrame(log), stats


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def build_report(raw, clean_df, log_df, stats, info, in_path) -> str:
    L = []
    p = L.append
    p("=" * 72)
    p("DATA CLEANING REPORT")
    p("=" * 72)
    p(f"Workbook      : {in_path}")
    p(f"Sheets        : {info['all_sheets']}  -> using '{info['sheet']}'")
    p(f"Header row    : Excel row {info['header_row']}")
    p(f"Data rows     : Excel rows {info['first_data_row']}-{info['last_data_row']}")
    p(f"Blank rows    : {len(info['blank_rows'])}")
    p("Predictors    : " + ", ".join(PREDICTORS))
    p("Target        : " + f"{TARGET}  (header '{info['original_headers'][TARGET]}')")
    p("")
    p("-- Row counts " + "-" * 57)
    p(f"Rows before cleaning                : {stats['rows_raw']}")
    p(f"Dropped: unmappable target label    : {len(stats['unmapped_target'])}")
    p(f"Dropped: exact duplicates           : {len(stats['duplicates_dropped'])}")
    p(f"Rows after cleaning                 : {stats['rows_final']}")
    p("")
    p("-- Raw target labels (as typed in Excel) " + "-" * 31)
    for k, v in sorted(stats["raw_target_labels"].items(), key=lambda kv: -kv[1]):
        p(f"  {k:<14}{v:>5}")
    p("")
    p("-- Class counts " + "-" * 55)
    for label, d in (("before duplicate removal", stats["class_counts_before_dedup"]),
                     ("after cleaning", stats["class_counts_after"])):
        n = sum(d.values())
        p(f"  {label:<26} 0 = {d.get(0, 0):>4} ({d.get(0, 0) / n:5.1%})   "
          f"1 = {d.get(1, 0):>4} ({d.get(1, 0) / n:5.1%})   total {n}")
    p("")
    p("-- Duplicate handling " + "-" * 49)
    p("Rule: records identical on all 8 predictors + target after text recovery and")
    p("      target standardisation; the FIRST (lowest Excel row) is kept.")
    p(f"Exact duplicates in the raw cells    : {stats['duplicates_identical_in_raw_cells']}")
    p(f"Duplicates removed (after recovery)  : {len(stats['duplicates_dropped'])}")
    for d in stats["duplicates_dropped"]:
        p(f"  dropped row {d['excel_row']:>4}  (duplicate of row {d['duplicate_of_excel_row']})")
    p("")
    p("-- Text recovered / markers blanked, by column (kept rows) " + "-" * 13)
    p(f"{'column':<28}{'text->number':>13}{'marker->blank':>15}")
    for col in PREDICTORS:
        sub = log_df[(log_df["column"] == col)]
        p(f"{col:<28}{(sub['action'] == 'text_to_number').sum():>13}"
          f"{(sub['action'] == 'missing_marker_to_blank').sum():>15}")
    p("")
    p("-- Missing values by predictor (blank in cleaned_data.csv) " + "-" * 13)
    p(f"{'column':<28}{'missing':>8}{'%':>8}   marker  zero  range  other")
    n = len(clean_df)
    for col in PREDICTORS:
        r = stats["missing_reasons"][col]
        miss = int(clean_df[col].isna().sum())
        other = r["unparseable"] + r["non_integer"]
        p(f"{col:<28}{miss:>8}{miss / n:>8.1%}   {r['marker']:>6}{r['zero']:>6}{r['range']:>7}{other:>7}")
    any_missing = int(clean_df[PREDICTORS].isna().any(axis=1).sum())
    p(f"Rows with at least one missing predictor: {any_missing} of {n} ({any_missing / n:.1%})")
    p(f"Missing target values                  : {int(clean_df[TARGET].isna().sum())}")
    p("")
    p("-- Cleaned predictor ranges (non-missing) " + "-" * 29)
    desc = clean_df[PREDICTORS].astype(float).describe().loc[["count", "min", "50%", "max"]].T
    p(desc.round(3).to_string())
    p("")
    p("Decisions: 0 in glucose/blood_pressure/skin_thickness/insulin/bmi is treated as")
    p("'not measured' (blank). Pregnancies = 0 is kept. Out-of-range values are blanked,")
    p("never 'repaired' (e.g. Age 500 is not guessed to be 50). Nothing is imputed.")
    return "\n".join(L)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
PRETTY = {
    "pregnancies": "Pregnancies (count)", "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Blood pressure (mmHg)", "skin_thickness": "Skin thickness (mm)",
    "insulin": "Insulin (mu U/ml)", "bmi": "BMI (kg/m$^2$)",
    "diabetes_pedigree_function": "Diabetes pedigree function", "age": "Age (years)",
}
COLORS = {0: "#4C78A8", 1: "#E4572E"}


def plot_class_balance(df, path):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(["0 = Negative", "1 = Positive"], counts.values,
                  color=[COLORS[0], COLORS[1]])
    for b, c in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, c + counts.max() * 0.01,
                f"{c}  ({c / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_xlabel("Target class")
    ax.set_ylabel("Number of records")
    ax.set_title(f"Class balance after cleaning (n = {counts.sum()})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distributions(df, path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), PREDICTORS):
        x = df[col].astype(float)
        if col == "pregnancies":   # discrete counts: one bin per integer
            bins = np.arange(x.min() - 0.5, x.max() + 1.5, 1)
        else:
            bins = np.histogram_bin_edges(x.dropna(), bins=20)
        for cls, name in ((0, "0 = Negative"), (1, "1 = Positive")):
            ax.hist(x[df[TARGET] == cls].dropna(), bins=bins, alpha=0.6,
                    color=COLORS[cls], label=name)
        ax.set_title(f"{PRETTY[col].split(' (')[0]}  (missing: {int(x.isna().sum())})", fontsize=10)
        ax.set_xlabel(PRETTY[col])
        ax.set_ylabel("Records")
    axes[0, 0].legend(title="Target")
    fig.suptitle("Feature distributions by class (cleaned data, blanks excluded)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_correlations(df, path):
    cols = PREDICTORS + [TARGET]
    corr = df[cols].astype(float).corr(method="pearson")  # pairwise-complete
    labels = [c.replace("diabetes_pedigree_function", "pedigree_func") for c in cols]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 else "black")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Pearson correlation")
    ax.set_title("Correlation matrix of predictors and target\n(pairwise-complete, blanks ignored)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return corr


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEFAULT_INPUT, help="path to the .xlsx workbook")
    ap.add_argument("--sheet", default=None, help="sheet name (default: auto-detect)")
    ap.add_argument("--outdir", default="outputs", help="output folder (default: outputs)")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Workbook not found: {in_path.resolve()}\n"
                         f"Put it in the project root or pass --input \"path\\to\\file.xlsx\"")
    out = Path(args.outdir)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    raw, info = load_raw(in_path, args.sheet)
    clean_df, log_df, stats = clean(raw)

    csv_path = out / "cleaned_data.csv"
    clean_df.to_csv(csv_path, index=False)            # blanks stay empty
    log_df.sort_values(["excel_row", "column"]).to_csv(out / "cleaning_log.csv", index=False,
                                                       encoding="utf-8-sig")

    report = build_report(raw, clean_df, log_df, stats, info, in_path)

    plot_class_balance(clean_df, out / "plots" / "01_class_balance.png")
    plot_distributions(clean_df, out / "plots" / "02_feature_distributions.png")
    corr = plot_correlations(clean_df, out / "plots" / "03_correlation_heatmap.png")

    tc = corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
    report += "\n\n-- Correlation with target (Pearson, pairwise-complete) " + "-" * 16 + "\n"
    report += "\n".join(f"  {k:<28}{v:>7.3f}" for k, v in tc.items())
    report += "\n\nFiles written to: " + str(out.resolve())
    report += "\n  cleaned_data.csv, cleaning_log.csv, cleaning_report.txt, plots/*.png"

    (out / "cleaning_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
