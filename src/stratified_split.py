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


# helper to turn string labels into 0/1
def binary_labels(labels: pd.Series) -> pd.Series:
    unexpected = set(labels.astype(str).unique()) - {NEGATIVE_LABEL, POSITIVE_LABEL}
    if unexpected:
        raise ValueError(f"Unexpected labels in '{LABEL_COLUMN}': {sorted(unexpected)}")
    return labels.astype(str).map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1})


# standard random split keeping class balance (stratified)
def make_full_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = binary_labels(data[LABEL_COLUMN])
    train_indices, test_indices = train_test_split(
        data.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return data.loc[train_indices], data.loc[test_indices]


# drop exact duplicate rows first, then do the stratified split
def make_unique_records_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_records = data.drop_duplicates().copy() # just a sensitivity check
    y = binary_labels(unique_records[LABEL_COLUMN])
    train_indices, test_indices = train_test_split(
        unique_records.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return unique_records.loc[train_indices], unique_records.loc[test_indices]


# grouped split - stops identical predictor combos from crossing the boundary
def make_grouped_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [column for column in data.columns if column != LABEL_COLUMN]
    
    # give every unique combination of predictors a group id
    group_frame = pd.DataFrame(
        {
            "predictor_group": data.groupby(features, sort=False, dropna=False).ngroup(),
        },
        index=data.index,
    )
    groups = group_frame["predictor_group"]

    # find the majority class for each group to stratify by it
    group_labels = (
        data.assign(_binary=binary_labels(data[LABEL_COLUMN]))
        .assign(_group=groups)
        .groupby("_group", sort=False)["_binary"]
        .agg(lambda values: int(values.mode().iloc[0]))
    )
    y_group = groups.map(group_labels)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    
    # hold out fold (seed % 5) -> as in randomforest.py. 
    # always taking the first fold put the 2508-row attack pattern in the test set every time
    folds = list(splitter.split(data.index.to_numpy(), y_group.to_numpy(), groups.to_numpy()))
    train_positions, test_positions = folds[RANDOM_STATE % 5]

    train_indices = data.index.to_numpy()[train_positions]
    test_indices = data.index.to_numpy()[test_positions]
    train = data.loc[train_indices]
    test = data.loc[test_indices]

    # verify that no predictor combination crosses the split boundary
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


# quick helper to summarise how many rows and classes in each split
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)

    if LABEL_COLUMN not in data.columns:
        raise ValueError(f"Expected label column '{LABEL_COLUMN}' in {DATA_PATH}")

    # generate all three versions of the split
    conditions = {
        "full_data": make_full_split(data),
        "unique_records_only": make_unique_records_split(data),
        "group_aware": make_grouped_split(data),
    }

    summary_rows = []
    assignment_rows = []

    # loop through the splits, record the summary stats, track exactly which row went where
    for condition, (train, test) in conditions.items():
        counts = split_counts(train, test)
        summary_rows.append(
            {
                "condition": condition,
                "seed": RANDOM_STATE,
                "test_fraction": TEST_SIZE,
                "source_rows": len(data) if condition != "unique_records_only" else len(data.drop_duplicates()),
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