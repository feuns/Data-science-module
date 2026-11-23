"""
create presentation ready plots from the dataset audit and model evaluation csvs

each function produces one or more figures and saves them in output/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# central paths keep all generated assets together with the source datasets
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COUNTS_PATH = OUTPUT_DIR / "label_counts.csv"
DUPLICATE_AUDIT_PATH = OUTPUT_DIR / "duplicate_audit.csv"
RESULTS_PATH = OUTPUT_DIR / "model_evaluation_results.csv"

# human readable labels are separated from csv keys for clearer plot annotations
CONDITION_LABELS = {
    "full_data": "Full data",
    "exact_duplicates_removed": "Duplicates removed",
    "predictor_identical_rows_kept_together": "Predictors kept together",
}
CONDITION_ORDER = list(CONDITION_LABELS)
MODEL_LABELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
WEIGHT_LABELS = {"unweighted": "Unweighted", "weighted": "Class-weighted"}


def save_figure(name: str) -> None:
    # apply shared spacing, save a high-resolution png, and close the figure
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / name, dpi=200, bbox_inches="tight")
    plt.close()


def plot_label_balance() -> None:
    # plot the number and percentage of natural versus attack records
    counts = pd.read_csv(LABEL_COUNTS_PATH)
    counts["percentage"] = counts["count"] / counts["count"].sum() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts["marker"], counts["count"], color=["#4C78A8", "#F58518"])
    ax.set_title("Class Distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Record count")
    ax.set_ylim(0, counts["count"].max() * 1.16)

    # display both absolute and relative class sizes beside each bar
    for bar, row in zip(bars, counts.itertuples()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 150,
            f"{row.count:,}\n({row.percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    save_figure("graph_label_balance.png")


def plot_duplicate_audit() -> None:
    # compare exact duplicates, repeated predictors, and conflicting labels
    audit = pd.read_csv(DUPLICATE_AUDIT_PATH).set_index("metric")
    categories = pd.DataFrame(
        {
            "category": [
                "Exact duplicate rows",          # short y axis label
                "Repeated predictor rows",       
                "Conflicting predictor groups",  
            ],
            "count": [
                audit.loc["exact_duplicate_records", "value"],
                audit.loc["repeated_predictor_rows", "value"],
                audit.loc["predictor_combinations_with_conflicting_labels", "value"],
            ],
            "unit": ["Rows", "Rows", "Unique predictor combinations"],
        }
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = ["#4C78A8", "#72B7B2", "#B279A2"]
    bars = ax.barh(
        categories["category"],
        categories["count"],
        color=colors,
    )
    ax.invert_yaxis()
    ax.set_title("Duplicate and Predictor-Combination Audit")
    ax.set_xlabel("Count")
    ax.xaxis.set_major_formatter(lambda value, _: f"{int(value):,}")

    # compact legend, short names and exact counts keep it readable at presentation size
    short_names = ["Exact duplicates", "Repeated predictors", "Conflict groups"]
    legend_handles = [
        plt.Line2D(
            [0], [0],
            linestyle="none",
            marker="s",
            markersize=7,
            markerfacecolor=color,
            markeredgecolor="none",
            label=f"{name}: {int(count):,}",
        )
        for name, count, color in zip(short_names, categories["count"], colors)
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0,
        frameon=False,
        handlelength=1,
        columnspacing=0.8,
        prop={"size": 8},
    )

    save_figure("graph_duplicate_audit.png")


def prepare_results() -> pd.DataFrame:
    # load evaluation rows and add ordered, presentation-friendly labels
    results = pd.read_csv(RESULTS_PATH)
    results["condition"] = pd.Categorical(
        results["condition"], categories=CONDITION_ORDER, ordered=True
    )
    results["weight_label"] = results["class_weighting"].map(WEIGHT_LABELS)
    results["model_label"] = results["model"].map(MODEL_LABELS)
    return results


def plot_metric_by_condition(results: pd.DataFrame, metric: str, title: str, filename: str) -> None:
    # plot a metric by split protocol, separately for each model and weighting mode
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    palette = {"Unweighted": "#4C78A8", "Class-weighted": "#E45756"}

    for ax, (model_key, model_label) in zip(axes, MODEL_LABELS.items()):
        model_results = results.loc[results["model"] == model_key]
        summary = (
            model_results.groupby(["condition", "class_weighting"], observed=True)[metric]
            .agg(["mean", "std"])
            .reset_index()
        )
        summary["weight_label"] = summary["class_weighting"].map(WEIGHT_LABELS)
        summary["x"] = summary["condition"].cat.codes

        # error bars show seed to seed variability for each protocol
        for weight in ["unweighted", "weighted"]:
            subset = summary.loc[summary["class_weighting"] == weight].sort_values("x")
            ax.errorbar(
                subset["x"], subset["mean"], yerr=subset["std"], marker="o",
                markersize=7, linewidth=2, capsize=4,
                color=palette[WEIGHT_LABELS[weight]], label=WEIGHT_LABELS[weight],
            )

        ax.set_title(model_label)
        ax.set_xticks(range(len(CONDITION_ORDER)))
        ax.set_xticklabels([CONDITION_LABELS[item] for item in CONDITION_ORDER], rotation=25, ha="right")
        ax.set_xlabel("Split protocol")
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel(title)
    axes[0].legend(title="Class weighting", loc="best")
    fig.suptitle(f"{title} by Split Protocol", fontsize=14)
    save_figure(filename)


def plot_weighting_effect(results: pd.DataFrame, metric: str, title: str, filename: str) -> None:
    # plot weighted vs unweighted changes for every model and split protocol
    summary = (
        results.groupby(["condition", "model", "class_weighting"], observed=True)[metric]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for ax, (model_key, model_label) in zip(axes, MODEL_LABELS.items()):
        model_summary = summary.loc[summary["model"] == model_key]
        for condition_key in CONDITION_ORDER:
            subset = model_summary.loc[model_summary["condition"] == condition_key]
            values = subset.set_index("class_weighting")[metric]
            if set(values.index) != {"unweighted", "weighted"}:
                continue

            x = np.array([0, 1])
            y = np.array([values.loc["unweighted"], values.loc["weighted"]])
            ax.plot(x, y, marker="o", linewidth=1.8, label=CONDITION_LABELS[condition_key])

        ax.set_title(model_label)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Unweighted", "Class-weighted"])
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(title="Split protocol", loc="best")
    fig.suptitle(f"Effect of Class Weighting on {title}", fontsize=14)
    save_figure(filename)


def plot_confusion_example(results: pd.DataFrame) -> None:
    # create representative confusion matrix for one fixed seed and model run
    row = results.loc[
        (results["condition"] == "full_data")
        & (results["seed"] == 42)
        & (results["model"] == "random_forest")
        & (results["class_weighting"] == "weighted")
    ]
    if len(row) != 1:
        raise RuntimeError("Example run could not be identified uniquely")

    row = row.iloc[0]
    matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
        xticklabels=["Predicted Natural", "Predicted Attack"],
        yticklabels=["Actual Natural", "Actual Attack"], ax=ax,
    )
    ax.set_title("Example Confusion Matrix - Random Forest, Class-weighted\nFull data, seed 42")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    save_figure("graph_example_confusion_matrix.png")


def main() -> None:
    # generate every presentation chart from the current output CSV files
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_label_balance()
    plot_duplicate_audit()

    results = prepare_results()
    plot_metric_by_condition(results, "attack_recall", "Attack recall", "graph_attack_recall_by_condition.png")
    plot_metric_by_condition(results, "false_positive_rate", "False-positive rate", "graph_false_positive_rate_by_condition.png")
    plot_weighting_effect(results, "attack_recall", "Attack recall", "graph_weighting_effect_recall.png")
    plot_weighting_effect(results, "false_positive_rate", "False-positive rate", "graph_weighting_effect_false_positive.png")
    plot_confusion_example(results)

    print("Saved graphs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
