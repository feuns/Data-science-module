"""
evaluate three classifiers under three duplicate-aware split protocols

presentation runs: five seeds, two class-weighting modes, and five metrics
script exports aggregate variability and single-run confusion counts to output
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COLUMN = "marker"
POSITIVE_LABEL = "Attack"
NEGATIVE_LABEL = "Natural"
TEST_SIZE = 0.20
SEEDS = [42, 43, 44, 45, 46]


def binary_labels(labels: pd.Series) -> pd.Series:
    # validate labels and convert Natural / Attack to 0/1 for modelling
    unexpected = set(labels.astype(str).unique()) - {NEGATIVE_LABEL, POSITIVE_LABEL}
    if unexpected:
        raise ValueError(f"Unexpected labels in '{LABEL_COLUMN}': {sorted(unexpected)}")
    return labels.astype(str).map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1})


def grouped_split(data: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    # use StratifiedGroupKFold so repeated predictor patterns remain together
    features = [column for column in data.columns if column != LABEL_COLUMN]
    y_binary = binary_labels(data[LABEL_COLUMN])

    predictor_strings = data[features].astype(str).agg("\x1f".join, axis=1)
    group_codes = pd.factorize(predictor_strings, sort=False)[0]

    groups = pd.DataFrame({"binary": y_binary, "group": group_codes})
    majority_labels = groups.groupby("group", sort=False)["binary"].agg(
        lambda values: int(values.mode().iloc[0])
    )
    group_labels = np.asarray([majority_labels.iloc[group] for group in group_codes])

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    # rotate the held-out fold with the seed. one predictor pattern covers about 16% of
    # all rows (2,508 attacks), so always taking fold 0 put it in the test set on every seed
    folds = list(splitter.split(data.index.to_numpy(), group_labels, group_codes))
    train_positions, test_positions = folds[seed % 5]

    train = data.iloc[train_positions].copy()
    test = data.iloc[test_positions].copy()

    train_keys = set(map(tuple, train[features].itertuples(index=False, name=None)))
    test_keys = set(map(tuple, test[features].itertuples(index=False, name=None)))
    if train_keys.intersection(test_keys):
        raise RuntimeError("Predictor-identical row appears in both train and test")

    return train, test


def make_split(data: pd.DataFrame, condition: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if condition == "full_data":
        y = binary_labels(data[LABEL_COLUMN])
        train_indices, test_indices = train_test_split(
            data.index,
            test_size=TEST_SIZE,
            random_state=seed,
            stratify=y,
        )
        return data.loc[train_indices].copy(), data.loc[test_indices].copy()

    if condition == "exact_duplicates_removed":
        deduplicated = data.drop_duplicates().copy()
        y = binary_labels(deduplicated[LABEL_COLUMN])
        train_indices, test_indices = train_test_split(
            deduplicated.index,
            test_size=TEST_SIZE,
            random_state=seed,
            stratify=y,
        )
        return deduplicated.loc[train_indices].copy(), deduplicated.loc[test_indices].copy()

    if condition == "predictor_identical_rows_kept_together":
        return grouped_split(data, seed)

    raise ValueError(f"Unknown condition: {condition}")


def build_model(model_name: str, weight_variant: str, seed: int, numeric_columns: list[str]) -> Pipeline:
    # build an imputation/scaling pipeline with one of three classifiers
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            class_weight="balanced" if weight_variant == "weighted" else None,
            max_iter=1000,
            random_state=seed,
            solver="lbfgs",
        )
    elif model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced" if weight_variant == "weighted" else None,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            n_estimators=100,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, numeric_columns)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("classifier", classifier),
        ]
    )


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    # return confusion counts and evaluation metrics with Attack as positive
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "attack_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def main() -> None:
    # run the full cartesian evaluation: protocols x seeds x models x weighting modes
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)

    if LABEL_COLUMN not in data.columns:
        raise ValueError(f"Expected label column '{LABEL_COLUMN}' in {DATA_PATH}")

    conditions = [
        "full_data",
        "exact_duplicates_removed",
        "predictor_identical_rows_kept_together",
    ]
    models = ["logistic_regression", "random_forest", "gradient_boosting"]
    weight_variants = ["unweighted", "weighted"]

    results = []

    for condition in conditions:
        for seed in SEEDS:
            train, test = make_split(data, condition, seed)
            X_train = train.drop(columns=LABEL_COLUMN)
            y_train = binary_labels(train[LABEL_COLUMN])
            X_test = test.drop(columns=LABEL_COLUMN)
            y_test = binary_labels(test[LABEL_COLUMN])

            numeric_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()

            for model_name in models:
                for weight_variant in weight_variants:
                    model = build_model(model_name, weight_variant, seed, numeric_columns)

                    fit_kwargs = {}
                    if model_name == "gradient_boosting" and weight_variant == "weighted":
                        counts = y_train.value_counts()
                        sample_weight = y_train.map(
                            {0: len(y_train) / (2 * counts.loc[0]),
                             1: len(y_train) / (2 * counts.loc[1])}
                        ).to_numpy()
                        fit_kwargs["classifier__sample_weight"] = sample_weight

                    model.fit(X_train, y_train, **fit_kwargs)
                    y_pred = model.predict(X_test)
                    metrics = compute_metrics(y_test, y_pred)

                    results.append(
                        {
                            "condition": condition,
                            "seed": seed,
                            "model": model_name,
                            "class_weighting": weight_variant,
                            "train_rows": len(train),
                            "test_rows": len(test),
                            "train_natural": int((y_train == 0).sum()),
                            "train_attack": int((y_train == 1).sum()),
                            "test_natural": int((y_test == 0).sum()),
                            "test_attack": int((y_test == 1).sum()),
                            "test_fraction": TEST_SIZE,
                            **metrics,
                        }
                    )

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "model_evaluation_results.csv", index=False)

    metric_columns = [
        "attack_recall",
        "false_positive_rate",
        "precision",
        "f1",
        "accuracy",
    ]
    variability = (
        results_df.groupby(["condition", "model", "class_weighting"])[metric_columns]
        .agg(["mean", "std", "min", "max"])
        .round(6)
    )
    variability.columns = [f"{metric}_{stat}" for metric, stat in variability.columns]
    variability = variability.reset_index()
    variability.to_csv(OUTPUT_DIR / "model_evaluation_variability.csv", index=False)

    print(results_df.to_string(index=False))
    print("\nSeed variability:")
    print(variability.to_string(index=False))
    print("\nSaved:")
    print(OUTPUT_DIR / "model_evaluation_results.csv")
    print(OUTPUT_DIR / "model_evaluation_variability.csv")


if __name__ == "__main__":
    main()
