from pathlib import Path  # handy path tools for finding project files

import matplotlib.pyplot as plt  # plotting tools
import numpy as np  # numerical arrays
import pandas as pd  # reading and organizing tables
import seaborn as sns  # nicer looking heatmaps


# find the project folder based on where this script lives
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# keep all input and output files in the output folder
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COUNTS_PATH = OUTPUT_DIR / "label_counts.csv"
REPEAT_AUDIT_PATH = OUTPUT_DIR / "repeated_record_audit.csv"
RESULTS_PATH = OUTPUT_DIR / "model_evaluation_results.csv"


# use friendly names for the split types
CONDITION_LABELS = {
    "full_data": "Full data",
    "unique_records_only": "Unique records only",
    "group_aware": "Group-aware",
}

# keep the split types in this order in the charts
CONDITION_ORDER = list(CONDITION_LABELS)

# swap internal model names for readable chart labels
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}

# friendly labels for whether class weighting was used
WEIGHT_LABELS = {"unweighted": "Unweighted", "weighted": "Class-weighted"}


def save_figure(name: str) -> None:
    # tidy up spacing so labels do not get cut off
    plt.tight_layout()

    # save the chart at a crisp resolution
    plt.savefig(OUTPUT_DIR / name, dpi=200, bbox_inches="tight")

    # close it so the next chart starts fresh
    plt.close()


def plot_label_balance() -> None:
    # load the label counts from the csv file
    counts = pd.read_csv(LABEL_COUNTS_PATH)

    # work out what share of all records each label represents
    counts["percentage"] = counts["count"] / counts["count"].sum() * 100

    # make a simple bar chart for the label totals
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts["marker"], counts["count"], color=["#4C78A8", "#F58518"])

    # add clear chart labels and a little headroom above the bars
    ax.set_title("Class Distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Record count")
    ax.set_ylim(0, counts["count"].max() * 1.16)

    # show each count and its percentage just above its bar
    for bar, row in zip(bars, counts.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 150,
            f"{row.count:,}\n({row.percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # save the finished chart
    save_figure("graph_label_balance.png")


def plot_repetition_audit() -> None:
    # load the audit and use each metric name as its row label
    audit = pd.read_csv(REPEAT_AUDIT_PATH).set_index("metric")

    # pick out the three audit counts to be compared
    categories = pd.DataFrame(
        {
            "category": [
                "Rows identical to an earlier row",
                "Rows in repeated predictor combinations",
                "Predictor combinations with conflicting labels",
            ],
            "count": [
                audit.loc["repeated_record_occurrences", "value"],
                audit.loc["repeated_predictor_rows", "value"],
                audit.loc["predictor_combinations_with_conflicting_labels", "value"],
            ],
            # the counts describe slightly different things
            "unit": ["Rows", "Rows", "Unique predictor combinations"],
        }
    )

    # horizontal bars leave room for the longer category names
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(
        categories["category"],
        categories["count"],
        color=["#4C78A8", "#72B7B2", "#B279A2"],
    )

    # put the first category at the top and format the count axis
    ax.invert_yaxis()
    ax.set_title("Repeated Records and Feature-Vector Audit")
    ax.set_xlabel("Count")
    ax.xaxis.set_major_formatter(lambda value, _: f"{int(value):,}")

    # write each count and its unit beside the matching bar
    for bar, count, unit in zip(bars, categories["count"], categories["unit"]):
        ax.text(
            bar.get_width() + categories["count"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count):,} — {unit}",
            va="center",
        )

    # save the finished chart
    save_figure("graph_repetition_audit.png")


def prepare_results() -> pd.DataFrame:
    # read the model evaluation results
    results = pd.read_csv(RESULTS_PATH)

    # set the split categories and their display order
    results["condition"] = pd.Categorical(
        results["condition"],
        categories=CONDITION_ORDER,
        ordered=True,
    )

    # add readable labels for the weighting and model columns
    results["weight_label"] = results["class_weighting"].map(WEIGHT_LABELS)
    results["model_label"] = results["model"].map(MODEL_LABELS)

    # hand back the cleaned up results table
    return results


def plot_metric_by_condition(
    results: pd.DataFrame,
    metric: str,
    title: str,
    filename: str,
) -> None:
    # give each model its own panel and share the vertical scale
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    # use the same colors for weighting across all model panels
    palette = {"Unweighted": "#4C78A8", "Class-weighted": "#E45756"}

    # make one panel for each model
    for ax, (model_key, model_label) in zip(axes, MODEL_LABELS.items()):
        model_results = results.loc[results["model"] == model_key]

        # calculate the average and spread for each split and weighting setup
        summary = (
            model_results.groupby(
                ["condition", "class_weighting"],
                observed=True,
            )[metric]
            .agg(["mean", "std"])
            .reset_index()
        )

        # turn the split categories into positions for the horizontal axis
        summary["weight_label"] = summary["class_weighting"].map(WEIGHT_LABELS)
        summary["x"] = summary["condition"].cat.codes

        # draw one line for each weighting setup
        for weight in ["unweighted", "weighted"]:
            subset = summary.loc[
                summary["class_weighting"] == weight
            ].sort_values("x")

            # show the average with standard deviation error bars
            ax.errorbar(
                subset["x"],
                subset["mean"],
                yerr=subset["std"],
                marker="o",
                markersize=7,
                linewidth=2,
                capsize=4,
                color=palette[WEIGHT_LABELS[weight]],
                label=WEIGHT_LABELS[weight],
            )

        # label this model panel and its split categories
        ax.set_title(model_label)
        ax.set_xticks(range(len(CONDITION_ORDER)))
        ax.set_xticklabels(
            [CONDITION_LABELS[item] for item in CONDITION_ORDER],
            rotation=25,
            ha="right",
        )
        ax.set_xlabel("Split protocol")
        ax.grid(axis="y", alpha=0.3)

    # label the shared vertical axis and add a legend
    axes[0].set_ylabel(title)
    axes[0].legend(title="Class weighting", loc="best")
    fig.suptitle(f"{title} by Split Protocol", fontsize=14)

    # save the finished chart
    save_figure(filename)


def plot_weighting_effect(
    results: pd.DataFrame,
    metric: str,
    title: str,
    filename: str,
) -> None:
    # get the average score for each model split and weighting setup
    summary = (
        results.groupby(
            ["condition", "model", "class_weighting"],
            observed=True,
        )[metric]
        .mean()
        .reset_index()
    )

    # stack the model panels vertically and share the weighting axis
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # draw one panel for each model
    for ax, (model_key, model_label) in zip(axes, MODEL_LABELS.items()):
        model_summary = summary.loc[summary["model"] == model_key]

        # add a line for each split protocol
        for condition_key in CONDITION_ORDER:
            subset = model_summary.loc[
                model_summary["condition"] == condition_key
            ]

            # skip this line if either weighting result is missing
            values = subset.set_index("class_weighting")[metric]
            if set(values.index) != {"unweighted", "weighted"}:
                continue

            # plot the unweighted and class weighted scores side by side
            x = np.array([0, 1])
            y = np.array(
                [values.loc["unweighted"], values.loc["weighted"]]
            )
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=1.8,
                label=CONDITION_LABELS[condition_key],
            )

        # label the panel and show the weighting options
        ax.set_title(model_label)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Unweighted", "Class-weighted"])
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.3)

    # add one legend for all the split protocol lines
    axes[0].legend(title="Split protocol", loc="best")
    fig.suptitle(f"Effect of Class Weighting on {title}", fontsize=14)

    # save the finished chart
    save_figure(filename)


def plot_confusion_example(results: pd.DataFrame) -> None:
    # find the specific run used as the example
    row = results.loc[
        (results["condition"] == "full_data")
        & (results["seed"] == 42)
        & (results["model"] == "random_forest")
        & (results["class_weighting"] == "weighted")
    ]

    # stop if the example row is missing or appears more than once
    if len(row) != 1:
        raise RuntimeError("Example run could not be identified uniquely")

    # arrange the counts in the usual confusion matrix layout
    row = row.iloc[0]
    matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])

    # draw a heatmap with the counts written in each cell
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        square=True,
        xticklabels=["Predicted Natural", "Predicted Attack"],
        yticklabels=["Actual Natural", "Actual Attack"],
        ax=ax,
    )

    # make the example setup clear in the chart labels
    ax.set_title(
        "Example Confusion Matrix — Random Forest, Class-weighted\n"
        "Full data, seed 42"
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

    # save the finished chart
    save_figure("graph_example_confusion_matrix.png")


def main() -> None:
    # create the output folder if it is not already there
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # make charts for the label balance and repetition audit
    plot_label_balance()
    plot_repetition_audit()

    # load and prepare the model results once for the remaining charts
    results = prepare_results()

    # compare attack recall across split protocols
    plot_metric_by_condition(
        results,
        "attack_recall",
        "Attack recall",
        "graph_attack_recall_by_condition.png",
    )

    # compare false positive rates across split protocols
    plot_metric_by_condition(
        results,
        "false_positive_rate",
        "False-positive rate",
        "graph_false_positive_rate_by_condition.png",
    )

    # show how class weighting changes attack recall
    plot_weighting_effect(
        results,
        "attack_recall",
        "Attack recall",
        "graph_weighting_effect_recall.png",
    )

    # show how class weighting changes the false positive rate
    plot_weighting_effect(
        results,
        "false_positive_rate",
        "False-positive rate",
        "graph_weighting_effect_false_positive.png",
    )

    # make the example confusion matrix
    plot_confusion_example(results)

    # let the user know where the charts were saved
    print("Saved graphs to:", OUTPUT_DIR)


# only run the charts when this file is launched directly
if __name__ == "__main__":
    main()
