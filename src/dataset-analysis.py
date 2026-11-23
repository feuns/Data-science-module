"""
dataset integrity and descriptive audit for the IIoT FDIA project

this script loads the source CSV, validates the label scheme, identifies duplicate
patterns, exports audit tables, and creates exploratory charts under output
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# project level paths and label settings are centralized so presentation paths and class names can be updated in one place
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COLUMN = "marker"


def save_text(path: Path, text: str) -> None:
    """Write a UTF-8 audit report to disk."""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    # run the audit, export results, generate charts, and print the report
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # a clear label error is better than silently training an invalid model
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Expected label column '{LABEL_COLUMN}' in {DATA_PATH}")

    # every column except the label is treated as a predictor
    features = [column for column in df.columns if column != LABEL_COLUMN]

    # normalise only for validation, while preserving the original labels in exports
    marker_counts = df[LABEL_COLUMN].value_counts(dropna=False)
    markers = set(marker_counts.index.dropna().astype(str).str.lower())
    natural_is_negative = "natural" in markers
    attack_is_positive = "attack" in markers

    # exact duplicates include the label, repeated predictors may have conflicting labels
    exact_duplicate_count = int(df.duplicated().sum())
    repeated_predictor_mask = df.duplicated(subset=features, keep=False)
    repeated_predictor_row_count = int(repeated_predictor_mask.sum())

    # count distinct labels for each predictor combination, more than one label demonstrates a conflicting or ambiguous training pattern
    labels_per_predictor = (
        df.groupby(features, dropna=False)[LABEL_COLUMN]
        .nunique(dropna=False)
    )
    conflicting_predictor_row_count = int(labels_per_predictor.gt(1).sum())

    conflict_keys = labels_per_predictor.index[labels_per_predictor.gt(1)]
    if conflict_keys is not None and len(conflict_keys) > 0:
        conflicts = df.merge(
            pd.DataFrame(index=conflict_keys).reset_index(),
            on=features,
            how="inner",
        )
        conflicting_record_row_count = int(len(conflicts))
    else:
        conflicts = df.iloc[0:0].copy()
        conflicting_record_row_count = 0

    # build a plain text report for easy presentation
    audit = (
        "UKMNCT_IIoT_FDIA Preprocessing Audit\n"
        "=====================================\n\n"
        f"Source: {DATA_PATH}\n"
        f"Row count: {df.shape[0]}\n"
        f"Column count: {df.shape[1]}\n\n"
        "Column names:\n"
        + "\n".join(f"- {column}" for column in df.columns)
        + "\n\nData types:\n"
        + df.dtypes.astype(str).to_string()
        + "\n\nMissing values:\n"
        + df.isna().sum().to_string()
        + "\n\nLabel counts (marker):\n"
        + marker_counts.to_string()
        + "\n\nMarker validation:\n"
        + f"- Natural marker present: {'yes' if natural_is_negative else 'no'}\n"
        + f"- Natural confirmed as negative class: {'yes' if natural_is_negative else 'no'}\n"
        + f"- Attack marker present: {'yes' if attack_is_positive else 'no'}\n"
        + f"- Attack confirmed as positive class: {'yes' if attack_is_positive else 'no'}\n"
        + "\nDuplicate and repetition audit:\n"
        + f"- Exact duplicate records: {exact_duplicate_count}\n"
        + f"- Rows belonging to repeated predictor combinations: {repeated_predictor_row_count}\n"
        + f"- Unique predictor combinations: {df.drop_duplicates(subset=features).shape[0]}\n"
        + f"- Predictor combinations with conflicting labels: {conflicting_predictor_row_count}\n"
        + f"- Records belonging to conflicting predictor combinations: {conflicting_record_row_count}\n"
    )

    save_text(OUTPUT_DIR / "audit.txt", audit)

    # export a machine readable schema summary for the dashboard
    pd.DataFrame({
        "column": df.dtypes.index,
        "dtype": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percent": (df.isna().mean() * 100).values,
    }).to_csv(OUTPUT_DIR / "audit_columns.csv", index=False)

    marker_counts.rename("count").rename_axis("marker").reset_index().to_csv(
        OUTPUT_DIR / "label_counts.csv", index=False
    )

    # consolidate headline statistics for easy dashboard loading
    duplicate_summary = pd.DataFrame({
        "metric": [
            "row_count",
            "column_count",
            "exact_duplicate_records",
            "repeated_predictor_rows",
            "unique_predictor_combinations",
            "predictor_combinations_with_conflicting_labels",
            "records_in_conflicting_predictor_combinations",
        ],
        "value": [
            df.shape[0],
            df.shape[1],
            exact_duplicate_count,
            repeated_predictor_row_count,
            df.drop_duplicates(subset=features).shape[0],
            conflicting_predictor_row_count,
            conflicting_record_row_count,
        ],
    })
    duplicate_summary.to_csv(OUTPUT_DIR / "duplicate_audit.csv", index=False)

    if len(conflicts) > 0:
        conflicts.to_csv(OUTPUT_DIR / "conflicting_predictor_rows.csv", index=False)

    # use a consistent seaborn theme across the presentation charts
    sns.set_theme(style="whitegrid")

    # class balance chart
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=LABEL_COLUMN, hue=LABEL_COLUMN, palette="Set2", legend=False)
    plt.title("Natural vs Attack Label Counts")
    plt.xlabel("Marker")
    plt.ylabel("Record count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "label_counts.png", dpi=150)
    plt.close()

    # missing values, omitted entirely when no gaps exist
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) > 0:
        plt.figure(figsize=(10, 6))
        sns.barplot(x=missing.values, y=missing.index, hue=missing.index, legend=False)
        plt.title("Missing Values by Column")
        plt.xlabel("Missing value count")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "missing_values.png", dpi=150)
        plt.close()

    # distribution of the six variable columns with the greatest variance
    numeric_features = df.select_dtypes(include="number").columns.tolist()
    numeric_features = [column for column in numeric_features if df[column].nunique(dropna=False) > 1]
    variance_columns = df[numeric_features].var(numeric_only=True).nlargest(6).index.tolist()
    if variance_columns:
        plt.figure(figsize=(12, 7))
        df[variance_columns].plot(kind="box", subplots=True, layout=(2, 3), sharex=False)
        plt.suptitle("Distribution of the Six Highest-Variance Features", y=0.95)
        # reserve bottom/top space so the global title and subplots do not overlap
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=200)
        plt.close()

    print(audit)
    print(f"Audit files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

