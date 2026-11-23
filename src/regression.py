"""
run the single-seed logistic-regression baseline on the IIoT FDIA data

a median-imputation and standardisation pipeline is fitted only on training rows,
then a class-balanced classifier is evaluated and exported as csv reports
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COLUMN = "marker"
POSITIVE_LABEL = "Attack"
NEGATIVE_LABEL = "Natural"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def main() -> None:
    # fit the baseline pipeline and export metrics, confusion counts, and split counts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)

    if LABEL_COLUMN not in data.columns:
        raise ValueError(f"Expected label column '{LABEL_COLUMN}' in {DATA_PATH}")

    X = data.drop(columns=LABEL_COLUMN)
    y = data[LABEL_COLUMN].astype(str)

    missing_labels = set(y.unique()) - {NEGATIVE_LABEL, POSITIVE_LABEL}
    if missing_labels:
        raise ValueError(f"Unexpected labels in '{LABEL_COLUMN}': {sorted(missing_labels)}")

    y_binary = y.map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_binary,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_binary,
    )

    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    if len(numeric_columns) != X_train.shape[1]:
        non_numeric = [column for column in X_train.columns if column not in numeric_columns]
        raise ValueError(f"All predictors must be numeric; found non-numeric columns: {non_numeric}")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, numeric_columns)],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    # all preprocessing is fitted only on X_train inside this pipeline
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # calculate attack-focused metrics, positive label 1 is always Attack
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    attack_recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0
    precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
    accuracy = accuracy_score(y_test, y_pred)

    metrics = pd.DataFrame(
        {
            "metric": [
                "attack_recall",
                "false_positive_rate",
                "precision",
                "f1",
                "accuracy",
            ],
            "value": [attack_recall, false_positive_rate, precision, f1, accuracy],
        }
    )

    confusion = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Natural", "Actual Attack"],
        columns=["Predicted Natural", "Predicted Attack"],
    )

    split_summary = pd.DataFrame(
        {
            "split": ["train", "test"],
            "row_count": [len(X_train), len(X_test)],
            "natural_count": [
                int((y_train == 0).sum()),
                int((y_test == 0).sum()),
            ],
            "attack_count": [
                int((y_train == 1).sum()),
                int((y_test == 1).sum()),
            ],
        }
    )

    metrics.to_csv(OUTPUT_DIR / "logistic_regression_metrics.csv", index=False)
    confusion.to_csv(OUTPUT_DIR / "logistic_regression_confusion_matrix.csv")
    split_summary.to_csv(OUTPUT_DIR / "train_test_split_summary.csv", index=False)

    print("Stratified train/test split:")
    print(split_summary.to_string(index=False))
    print("\nLogistic regression metrics:")
    print(metrics.to_string(index=False, formatters={"value": lambda value: f"{value:.6f}"}))
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion.to_string())
    print("\nPreprocessing was fitted on training data only.")
    print(f"Metrics and split files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
