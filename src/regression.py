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


# find the project folder and set the data and output locations
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"

# keep the label names and split settings together
LABEL_COLUMN = "marker"
POSITIVE_LABEL = "Attack"
NEGATIVE_LABEL = "Natural"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def main() -> None:
    # create the output folder if it is not there yet
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # load the dataset
    data = pd.read_csv(DATA_PATH)

    # check that the expected target column is present
    if LABEL_COLUMN not in data.columns:
        raise ValueError(
            f"Expected label column '{LABEL_COLUMN}' in {DATA_PATH}"
        )

    # separate the predictor columns from the target labels
    X = data.drop(columns=LABEL_COLUMN)
    y = data[LABEL_COLUMN].astype(str)

    # check that the target contains only the expected labels
    missing_labels = set(y.unique()) - {
        NEGATIVE_LABEL,
        POSITIVE_LABEL,
    }
    if missing_labels:
        raise ValueError(
            f"Unexpected labels in '{LABEL_COLUMN}': "
            f"{sorted(missing_labels)}"
        )

    # convert natural to zero and attack to one
    y_binary = y.map(
        {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}
    )

    # split the data while keeping label proportions similar
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_binary,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_binary,
    )

    # find numeric predictors and check that none were missed
    numeric_columns = X_train.select_dtypes(
        include="number"
    ).columns.tolist()
    if len(numeric_columns) != X_train.shape[1]:
        non_numeric = [
            column
            for column in X_train.columns
            if column not in numeric_columns
        ]
        raise ValueError(
            "All predictors must be numeric "
            f"found non numeric columns {non_numeric}"
        )

    # fill missing values and standardise the numeric predictors
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # apply preprocessing to the numeric columns
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns)
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    # combine preprocessing with class balanced logistic regression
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

    # fit preprocessing on training data only then train the model
    model.fit(X_train, y_train)

    # predict labels for the held out test data
    y_pred = model.predict(X_test)

    # get the confusion matrix counts in natural then attack order
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1],
    ).ravel()

    # calculate the key classification metrics
    attack_recall = recall_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0,
    )
    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) else 0.0
    )
    precision = precision_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0,
    )
    f1 = f1_score(
        y_test,
        y_pred,
        pos_label=1,
        zero_division=0,
    )
    accuracy = accuracy_score(y_test, y_pred)

    # put the metric names and values into a table
    metrics = pd.DataFrame(
        {
            "metric": [
                "attack_recall",
                "false_positive_rate",
                "precision",
                "f1",
                "accuracy",
            ],
            "value": [
                attack_recall,
                false_positive_rate,
                precision,
                f1,
                accuracy,
            ],
        }
    )

    # arrange the confusion counts with actual labels in rows
    confusion = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Natural", "Actual Attack"],
        columns=["Predicted Natural", "Predicted Attack"],
    )

    # summarize how many examples of each label are in each split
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

    # save the metrics confusion matrix and split summary
    metrics.to_csv(
        OUTPUT_DIR / "logistic_regression_metrics.csv",
        index=False,
    )
    confusion.to_csv(
        OUTPUT_DIR / "logistic_regression_confusion_matrix.csv"
    )
    split_summary.to_csv(
        OUTPUT_DIR / "train_test_split_summary.csv",
        index=False,
    )

    # print the split details and evaluation results
    print("Stratified train/test split:")
    print(split_summary.to_string(index=False))
    print("\nLogistic regression metrics:")
    print(
        metrics.to_string(
            index=False,
            formatters={
                "value": lambda value: f"{value:.6f}"
            },
        )
    )
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(confusion.to_string())
    print("\nPreprocessing was fitted on training data only.")
    print(f"Metrics and split files saved to: {OUTPUT_DIR}")


# run the analysis when this file is launched directly
if __name__ == "__main__":
    main()
