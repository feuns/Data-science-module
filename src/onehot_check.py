"""
checks whether one hot encoding code like columns changes logistic regression
columns with 20 or fewer distinct values are one hot encoded
the remaining columns are standardised as before
runs unweighted logistic regression across three protocols and five seeds
saves results to output onehot check csv
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# reuse the data paths and helpers from the main analysis
from randomforest import (
    DATA_PATH,
    LABEL_COLUMN,
    OUTPUT_DIR,
    SEEDS,
    binary_labels,
    compute_metrics,
    make_split,
)

# columns with this many distinct values or fewer count as categorical
MAX_DISTINCT = 20


def main() -> None:
    # load the dataset and separate the predictors from the target
    data = pd.read_csv(DATA_PATH)
    features = [c for c in data.columns if c != LABEL_COLUMN]

    # sort predictors into code like columns and numeric columns
    categorical = [c for c in features if data[c].nunique() <= MAX_DISTINCT]
    numeric = [c for c in features if c not in categorical]

    # print a quick summary of the encoding setup
    print(
        f"{len(categorical)} columns one-hot encoded, "
        f"{len(numeric)} standardised"
    )

    # collect scores from every protocol seed and encoding variant
    rows = []

    # repeat the comparison for each data split protocol
    for protocol in ["full_data", "unique_records_only", "group_aware"]:
        # run each protocol with every configured random seed
        for seed in SEEDS:
            train, test = make_split(data, protocol, seed)

            # convert the target labels into binary values
            ytr = binary_labels(train[LABEL_COLUMN])
            yte = binary_labels(test[LABEL_COLUMN])

            # compare the original numeric codes with one hot encoding
            for variant in [
                "numeric codes (main analysis)",
                "one-hot encoded",
            ]:
                if variant.startswith("numeric"):
                    # impute missing values then standardise every predictor
                    prep = ColumnTransformer(
                        [
                            (
                                "n",
                                Pipeline(
                                    [
                                        (
                                            "i",
                                            SimpleImputer(strategy="median"),
                                        ),
                                        ("s", StandardScaler()),
                                    ]
                                ),
                                features,
                            )
                        ]
                    )
                else:
                    # one hot encode code like columns and standardise the rest
                    prep = ColumnTransformer(
                        [
                            (
                                "c",
                                OneHotEncoder(handle_unknown="ignore"),
                                categorical,
                            ),
                            (
                                "n",
                                Pipeline(
                                    [
                                        (
                                            "i",
                                            SimpleImputer(strategy="median"),
                                        ),
                                        ("s", StandardScaler()),
                                    ]
                                ),
                                numeric,
                            ),
                        ]
                    )

                # fit the preprocessing and logistic regression as one pipeline
                model = Pipeline(
                    [
                        ("prep", prep),
                        (
                            "clf",
                            LogisticRegression(
                                max_iter=1000,
                                random_state=seed,
                            ),
                        ),
                    ]
                ).fit(train[features], ytr)

                # save the run details and test set metrics
                rows.append(
                    {
                        "protocol": protocol,
                        "seed": seed,
                        "encoding": variant,
                        **compute_metrics(
                            yte,
                            model.predict(test[features]),
                        ),
                    }
                )

    # turn the collected results into a dataframe and save them
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "onehot_check.csv", index=False)

    # print mean and standard deviation for the main evaluation metrics
    print(
        result.groupby(["protocol", "encoding"])[
            ["attack_recall", "false_positive_rate", "accuracy"]
        ]
        .agg(["mean", "std"])
        .round(3)
        .to_string()
    )


# run the analysis only when this file is launched directly
if __name__ == "__main__":
    main()
