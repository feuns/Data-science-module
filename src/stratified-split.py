"""
demonstrate three train/test split protocols for the IIoT FDIA dataset

it compares an ordinary random split, exact-record deduplicated split, and a
predictor-grouped split that prevents identical predictor combinations crossing folds
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COLUMN = "marker"
POSITIVE_LABEL = "Attack"
NEGATIVE_LABEL = "Natural"
RANDOM_STATE = 42
TEST_SIZE = 0.20


# map text labels to 0/1 for consistent stratification and binary metrics
def binary_labels(labels: pd.Series) -> pd.Series:
    unexpected = set(labels.astype(str).unique()) - {NEGATIVE_LABEL, POSITIVE_LABEL}
    if unexpected:
        raise ValueError(f"Unexpected labels in '{LABEL_COLUMN}': {sorted(unexpected)}")
    return labels.astype(str).map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1})


def make_full_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # baseline -> random stratified split with duplicate rows kept in both pools
    y = binary_labels(data[LABEL_COLUMN])
    train_indices, test_indices = train_test_split(
        data.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return data.loc[train_indices], data.loc[test_indices]


def make_deduplicated_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # remove exact duplicate records before the stratified split
    deduplicated = data.drop_duplicates().copy()
    y = binary_labels(deduplicated[LABEL_COLUMN])
    train_indices, test_indices = train_test_split(
        deduplicated.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return deduplicated.loc[train_indices], deduplicated.loc[test_indices]


def make_grouped_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # keep identical predictor combinations together across train/test boundaries
    features = [column for column in data.columns if column != LABEL_COLUMN]
    group_frame = pd.DataFrame(
        {
            "predictor_group": data.groupby(features, sort=False, dropna=False).ngroup(),
        },
        index=data.index,
    )
    groups = group_frame["predictor_group"]

    group_labels = (
        data.assign(_binary=binary_labels(data[LABEL_COLUMN]))
        .assign(_group=groups)
        .groupby("_group", sort=False)["_binary"]
        .mean()
        .round()
        .astype(int)
    )
    y_group = groups.map(group_labels)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_positions, test_positions = next(
        splitter.split(data.index.to_numpy(), y_group.to_numpy(), groups.to_numpy())
    )

    train_indices = data.index.to_numpy()[train_positions]
    test_indices = data.index.to_numpy()[test_positions]
    train = data.loc[train_indices]
    test = data.loc[test_indices]

    # verify that no predictor combination crosses the split boundary.
    train_keys = set(
        map(tuple, train[features].drop_duplicates().itertuples(index=False, name=None))
    )
    test_keys = set(
        map(tuple, test[features].drop_duplicates().itertuples(index=False, name=None))
    )
    overlap = train_keys.intersection(test_keys)
    if overlap:
        raise RuntimeError(f"Predictor-identical overlap found across splits: {len(overlap)} groups")

    return train, test


def split_counts(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, int]:
    y_train = binary_labels(train[LABEL_COLUMN])
    y_test = binary_labels(test[LABEL_COLUMN])
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_natural": int((y_train == 0).sum()),
        "train_attack": int((y_train == 1).sum()),
        "test_natural": int((y_test == 0).sum()),
        "test_attack": int((y_test == 1).sum()),
    }


def main() -> None:
    # run all three protocols and export their row counts and assignments
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)

    if LABEL_COLUMN not in data.columns:
        raise ValueError(f"Expected label column '{LABEL_COLUMN}' in {DATA_PATH}")

    conditions = {
        "full_data": make_full_split(data),
        "exact_duplicates_removed": make_deduplicated_split(data),
        "predictor_identical_rows_kept_together": make_grouped_split(data),
    }

    summary_rows = []
    assignment_rows = []

    for condition, (train, test) in conditions.items():
        counts = split_counts(train, test)
        summary_rows.append(
            {
                "condition": condition,
                "seed": RANDOM_STATE,
                "test_fraction": TEST_SIZE,
                "source_rows": len(data) if condition != "exact_duplicates_removed" else len(data.drop_duplicates()),
                **counts,
            }
        )

        for split_name, split_data in (("train", train), ("test", test)):
            for source_index in split_data.index:
                assignment_rows.append(
                    {
                        "condition": condition,
                        "split": split_name,
                        "source_row_index": int(source_index),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    assignments = pd.DataFrame(assignment_rows)
    summary.to_csv(OUTPUT_DIR / "evaluation_split_summary.csv", index=False)
    assignments.to_csv(OUTPUT_DIR / "evaluation_split_assignments.csv", index=False)

    print(summary.to_string(index=False))
    print("\nSplit assignments and summary saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
