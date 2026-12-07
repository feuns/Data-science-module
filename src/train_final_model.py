"""
train the demo models and save the files used by the streamlit app
also write a processed copy of the dataset

the models use the 80 percent training part of the seed 42 random split
the processed file records that same split so the app can show
predictions for rows the models did not train on
"""

import json
from pathlib import Path

import joblib
import pandas as pd

# reuse the shared data paths and model helpers
from randomforest import (
    DATA_PATH,
    LABEL_COLUMN,
    OUTPUT_DIR,
    PROJECT_ROOT,
    binary_labels,
    build_model,
    compute_metrics,
    make_split,
)

# use seed 42 so the saved demo split stays consistent
SEED = 42

# set the folders for the saved models and processed dataset
MODEL_DIR = PROJECT_ROOT / "model"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    # create the output folders if needed
    MODEL_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # load the dataset and identify the predictor columns
    data = pd.read_csv(DATA_PATH)
    features = [c for c in data.columns if c != LABEL_COLUMN]

    # make the same random split used for the demo
    train, test = make_split(data, "full_data", SEED)

    # separate predictors and binary labels for each part
    X_train = train[features]
    y_train = binary_labels(train[LABEL_COLUMN])
    X_test = test[features]
    y_test = binary_labels(test[LABEL_COLUMN])

    # start the model info file with the split details
    info = {
        "seed": SEED,
        "features": features,
        "train_rows": len(train),
        "test_rows": len(test),
    }

    # collect model parameter details for a csv file
    param_rows = []

    # train each model using the same training and test rows
    for name in [
        "random_forest",
        "gradient_boosting",
        "logistic_regression",
    ]:
        # build an unweighted model and fit it on the training data
        model = build_model(name, "unweighted", SEED, features)
        model.fit(X_train, y_train)

        # record its scores on the held out test data
        info[name] = compute_metrics(
            y_test,
            model.predict(X_test),
        )

        # save the forest and boosting models for the app
        if name != "logistic_regression":
            joblib.dump(
                model,
                MODEL_DIR / f"fdia_{name}.joblib",
                compress=3,
            )

        # store each classifier setting for the hyperparameters report
        for key, value in model.named_steps["classifier"].get_params().items():
            param_rows.append(
                {
                    "model": name,
                    "parameter": key,
                    "value": value,
                }
            )

    # write model details as formatted json
    (MODEL_DIR / "model_info.json").write_text(
        json.dumps(info, indent=2)
    )

    # save the model parameter list as a csv file
    pd.DataFrame(param_rows).to_csv(
        OUTPUT_DIR / "model_hyperparameters.csv",
        index=False,
    )

    # start with the original dataset and add useful demo columns
    processed = data.copy()
    processed["label_binary"] = binary_labels(
        processed[LABEL_COLUMN]
    )

    # give matching predictor rows a shared pattern id and count
    processed["pattern_id"] = processed.groupby(
        features,
        sort=False,
    ).ngroup()
    processed["pattern_size"] = processed.groupby(
        "pattern_id"
    )["pattern_id"].transform("size")

    # mark every row as training then switch test rows to the test label
    processed["split_seed42"] = "train"
    processed.loc[test.index, "split_seed42"] = "test"

    # save the processed dataset for the app to use
    processed.to_csv(
        PROCESSED_DIR / "UKMNCT_IIoT_FDIA_processed.csv",
        index=False,
    )

    # print the model scores without repeating the long feature list
    print(
        json.dumps(
            {key: value for key, value in info.items() if key != "features"},
            indent=2,
        )
    )


# run the training script when launched directly
if __name__ == "__main__":
    main()
