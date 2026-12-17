"""Clean the supplied binary-classification workbook and create EDA plots.

Usage (Windows):
    python prepare_data.py "MLNN_assignment_data_2026A.xlsx"

Outputs are written beside the input workbook:
    cleaned_data.csv, cleaning_report.txt, class_balance.png,
    feature_distributions.png, correlation_heatmap.png
"""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("MLNN_assignment_data_2026A.xlsx")
SHEET = "Data"
HEADER_EXCEL_ROW = 2
TARGET = "Outcome / Target"
MISSING_MARKERS = {"", "?", "na", "n/a", "nan", "null", "missing", "-", "--"}


def numeric_value(value):
    """Recover a numeric value from numeric text, decimal commas, or units."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().replace('"', "").replace("'", "")
    if s in MISSING_MARKERS or s == "zero":
        return np.nan
    # Strip known units. In particular, BP entries like '74 mmHg' are valid.
    s = re.sub(r"(?:mg\s*/\s*dl|kg\s*/\s*m2|mu\s*u\s*/\s*ml|mm\s*hg)", "", s, flags=re.I)
    s = s.strip()
    # Workbook uses decimal commas, e.g. 0,351 and 43,1.
    if "," in s and "." not in s:
        s = s.replace(",", ".")
    s = re.sub(r"\s+", "", s)
    try:
        return float(s)
    except ValueError:
        return np.nan


def target_value(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().strip('"').strip("'")
    if s in {"1", "1.0", "yes", "y", "true", "positive", "pos"}:
        return 1
    if s in {"0", "0.0", "no", "n", "false", "negative", "neg"}:
        return 0
    return np.nan


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Workbook not found: {SOURCE.resolve()}")
    out_dir = SOURCE.resolve().parent
    raw = pd.read_excel(SOURCE, sheet_name=SHEET, header=HEADER_EXCEL_ROW - 1)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw.insert(0, "original_excel_row", np.arange(len(raw)) + HEADER_EXCEL_ROW + 1)
    if TARGET not in raw.columns:
        raise ValueError(f"Target column {TARGET!r} not found. Available: {raw.columns.tolist()}")

    predictors = [c for c in raw.columns if c not in {"original_excel_row", TARGET}]
    cleaned = raw.copy()

    # Count unit-bearing BP values that are successfully parsed as numbers.
    bp_col = next((c for c in predictors if c.lower().strip() == "blood pressure"), None)
    bp_unit_mask = raw[bp_col].astype(str).str.contains(r"mm\s*hg", case=False, regex=True, na=False) if bp_col else pd.Series(False, index=raw.index)
    for c in predictors:
        cleaned[c] = cleaned[c].map(numeric_value)
    cleaned[TARGET] = cleaned[TARGET].map(target_value)

    # Plausibility bounds. Zero pregnancies is a valid value and is preserved.
    ranges = {
        "Pregnancies": (0, 20), "glucose_level (mg/dL)": (1, 1000),
        "Blood Pressure": (1, 300), "SKIN_THICKNESS": (0, 150),
        "Insulin (mu U/ml)": (0, 10000), "BMI": (1, 150),
        "Diabetes_Pedigree_Func": (0, 20), "Age": (1, 120),
    }
    cleaning_notes = []
    for c in predictors:
        rule = next((bounds for name, bounds in ranges.items() if name.lower() == c.lower().strip()), None)
        if rule:
            low, high = rule
            bad = cleaned[c].notna() & ((cleaned[c] < low) | (cleaned[c] > high))
            if bad.any():
                cleaning_notes.append(f"{c}: converted {int(bad.sum())} out-of-range value(s) to missing (allowed {low}..{high}).")
                cleaned.loc[bad, c] = np.nan

    # Dataset convention: zero is a missing-measurement placeholder in these
    # physiological fields. Do not apply this rule to Pregnancies (zero is valid).
    zero_as_missing = ["glucose_level (mg/dL)", "Blood Pressure", "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI"]
    for c in zero_as_missing:
        if c in cleaned.columns:
            n = int((cleaned[c] == 0).sum())
            if n:
                cleaned.loc[cleaned[c] == 0, c] = np.nan
                cleaning_notes.append(f"{c}: converted {n} zero placeholder(s) to missing.")

    invalid_target_rows = cleaned.loc[cleaned[TARGET].isna(), "original_excel_row"].astype(int).tolist()
    cleaned = cleaned.loc[cleaned[TARGET].notna()].copy()
    cleaned[TARGET] = cleaned[TARGET].astype("int64")

    # Exact duplicates are defined on the eight cleaned predictors + target.
    # Keep first occurrence and record original Excel row numbers of later copies.
    duplicate_mask = cleaned.duplicated(subset=predictors + [TARGET], keep="first")
    duplicate_excel_rows = cleaned.loc[duplicate_mask, "original_excel_row"].astype(int).tolist()
    cleaned = cleaned.loc[~duplicate_mask].copy()
    restored_bp_count = int((bp_unit_mask.loc[cleaned.index] & cleaned[bp_col].notna()).sum()) if bp_col else 0
    cleaned.to_csv(out_dir / "cleaned_data.csv", index=False, na_rep="")

    # EDA plots generated from final de-duplicated cleaned data.
    sns.set_theme(style="whitegrid")
    counts = cleaned[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.8, 1.2), layout="constrained")
    ax.barh(["Negative (0)", "Positive (1)"], counts.values,
            color=["#315c7c", "#c85a32"], height=0.48)
    for position, count in enumerate(counts.values):
        ax.text(count + 9, position, f"{count} ({count / counts.sum():.1%})",
                va="center", fontsize=10)
    ax.invert_yaxis()
    ax.set(xlim=(0, counts.max() * 1.25), xlabel="Records")
    ax.tick_params(labelsize=9)
    fig.savefig(out_dir / "class_balance.png", dpi=220)
    plt.close(fig)

    units = {
        "Pregnancies": "count", "glucose_level (mg/dL)": "mg/dL",
        "Blood Pressure": "mmHg", "SKIN_THICKNESS": "mm",
        "Insulin (mu U/ml)": "mu U/ml", "BMI": "kg/m2",
        "Diabetes_Pedigree_Func": "score", "Age": "years",
    }
    labels = {
        "Pregnancies": "Pregnancies", "glucose_level (mg/dL)": "Glucose",
        "Blood Pressure": "Blood pressure", "SKIN_THICKNESS": "Skin thickness",
        "Insulin (mu U/ml)": "Insulin", "BMI": "BMI",
        "Diabetes_Pedigree_Func": "Pedigree score", "Age": "Age",
    }
    plot_cols = [c for c in predictors if cleaned[c].notna().any()]
    ncols = 4
    nrows = int(np.ceil(len(plot_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.1, 1.48 * nrows),
                             layout="constrained")
    axes = np.array(axes).reshape(-1)
    for ax, c in zip(axes, plot_cols):
        vals = cleaned[c].dropna()
        bins = np.histogram_bin_edges(vals, bins=20)
        for cls, label, col_hex in ((0, "Negative (0)", "#315c7c"), (1, "Positive (1)", "#c85a32")):
            ax.hist(cleaned.loc[cleaned[TARGET] == cls, c].dropna(), bins=bins, alpha=0.6,
                    color=col_hex, label=label)
        miss_n = int(cleaned[c].isna().sum())
        ax.set_title(f"{labels.get(c, c)} ({miss_n} missing)", fontsize=9)
        ax.set_xlabel(units.get(c, ""), fontsize=9)
        ax.tick_params(labelsize=8)
        ax.locator_params(axis="x", nbins=4)
        ax.locator_params(axis="y", nbins=3)
    axes[0].legend(fontsize=7.5)
    fig.supylabel("Records", fontsize=9)
    for ax in axes[len(plot_cols):]:
        ax.remove()
    fig.savefig(out_dir / "feature_distributions.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.9, 2.65), layout="constrained")
    corr = cleaned[predictors + [TARGET]].rename(
        columns={**labels, TARGET: "Target"}
    ).corr(numeric_only=True)
    sns.heatmap(corr, ax=ax, annot=True, annot_kws={"fontsize": 8.5},
                fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1,
                cbar_kws={"label": "Pearson r"})
    ax.tick_params(labelsize=8.5)
    plt.setp(ax.get_xticklabels(), rotation=24, ha="right")
    fig.savefig(out_dir / "correlation_heatmap.png", dpi=220)
    plt.close(fig)

    missing_counts = cleaned.isna().sum()
    class_counts = cleaned[TARGET].value_counts().sort_index()
    report_lines = [
        f"Source workbook: {SOURCE.name}",
        f"Worksheet: {SHEET}",
        f"Header row: Excel row {HEADER_EXCEL_ROW}",
        f"Target column: {TARGET}",
        f"Predictors ({len(predictors)}): {', '.join(predictors)}",
        f"Raw data rows: {len(raw)}",
        f"Blood-pressure readings restored from mmHg text: {restored_bp_count}",
        f"Invalid/missing target rows excluded: {len(invalid_target_rows)}",
        f"Original Excel rows excluded for invalid/missing target: {invalid_target_rows}",
        f"Exact duplicate records removed (8 predictors + target): {len(duplicate_excel_rows)}",
        f"Original Excel rows removed as duplicates (first copy retained): {duplicate_excel_rows}",
        f"Cleaned unique rows saved: {len(cleaned)}",
        f"Class counts: {class_counts.to_dict()}",
        "Missing values remaining by column:",
        missing_counts.to_string(),
        "",
        "Cleaning decisions:",
        "- Numeric strings, decimal commas, and known measurement units are parsed where valid.",
        "- Target variants are normalized to integer 0/1; unrecognized/missing target rows are excluded.",
        "- Plausibility-range violations are set to missing, not used to remove entire rows.",
        "- Zero pregnancies is valid and preserved. Zero values in glucose, blood pressure, skin thickness, insulin, and BMI are treated as missing-measurement placeholders.",
        "- Missing markers such as ?, NA, null, and missing remain blank in the CSV.",
        "- Exact duplicate rows are identified after cleaning using all eight predictors and target; the first is retained.",
        "- original_excel_row is retained for tracing; removed duplicate Excel rows are listed above.",
        "- Predictor missing values are left blank; no imputation is performed.",
        "",
        "Examples of parsing supported: '74 mmHg' -> 74, '28.1 kg/m2' -> 28.1, '116 mg/dL' -> 116, decimal comma '0,351' -> 0.351.",
    ]
    report_text = "\n".join(report_lines) + "\n"
    (out_dir / "cleaning_report.txt").write_text(report_text, encoding="utf-8", newline="\n")
    print(report_text)
    print("Generated: cleaned_data.csv, cleaning_report.txt, class_balance.png, feature_distributions.png, correlation_heatmap.png")


if __name__ == "__main__":
    main()
