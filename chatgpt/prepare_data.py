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
    restored_bp_count = int((bp_unit_mask & cleaned[bp_col].notna()).sum()) if bp_col else 0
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
    cleaned.to_csv(out_dir / "cleaned_data.csv", index=False, na_rep="")

    # EDA plots generated from final de-duplicated cleaned data.
    sns.set_theme(style="whitegrid")
    counts = cleaned[TARGET].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(counts.index.astype(str), counts.values)
    plt.xlabel("Target class (0 = negative, 1 = positive)")
    plt.ylabel("Records")
    plt.title("Class balance after cleaning and duplicate removal")
    plt.tight_layout()
    plt.savefig(out_dir / "class_balance.png", dpi=160)
    plt.close()

    plot_cols = [c for c in predictors if cleaned[c].notna().any()]
    ncols = 3
    nrows = int(np.ceil(len(plot_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.6 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, c in zip(axes, plot_cols):
        ax.hist(cleaned[c].dropna(), bins=25)
        ax.set_title(f"Distribution: {c}")
        ax.set_xlabel(c)
        ax.set_ylabel("Frequency")
    for ax in axes[len(plot_cols):]:
        ax.remove()
    fig.suptitle("Predictor feature distributions after cleaning", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    plt.figure(figsize=(10, 8))
    corr = cleaned[predictors + [TARGET]].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Pearson correlations: predictors and binary target")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png", dpi=160)
    plt.close()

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
