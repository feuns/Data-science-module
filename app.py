"""
interactive presentation dashboard for IIoT false data-injection detection

run from the project root with: streamlit run app.py
dashboard reads audit and model-result CSVs from the output/ directory
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

CONDITIONS = {
    "full_data": "Full data (random split)",
    "exact_duplicates_removed": "Exact duplicates removed",
    "predictor_identical_rows_kept_together": "Duplicate-aware (identical predictors kept together)",
}
SHORT = {
    "full_data": "Full data",
    "exact_duplicates_removed": "Duplicates removed",
    "predictor_identical_rows_kept_together": "Duplicate-aware",
}
MODELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
WEIGHTS = {"unweighted": "Unweighted", "weighted": "Class-weighted"}
METRICS = {
    "attack_recall": "Attack recall",
    "false_positive_rate": "False-positive rate",
    "precision": "Attack precision",
    "f1": "F1-score",
    "accuracy": "Accuracy",
}
COLORS = {"unweighted": "#4C78A8", "weighted": "#E45756"}

st.set_page_config(page_title="FDIA detection - duplicates & splits", layout="wide")


@st.cache_data
def load(name: str) -> pd.DataFrame:
    path = OUTPUT_DIR / name
    if not path.exists():
        st.error(f"Missing {path.name}. Run the scripts in src/ first (dataset-analysis.py, randomforest.py).")
        st.stop()
    return pd.read_csv(path)


labels = load("label_counts.csv")
dup = load("duplicate_audit.csv").set_index("metric")["value"]
results = load("model_evaluation_results.csv")

st.title("Detecting false data injection attacks in IIoT traffic")
st.caption(
    "UKMNCT_IIoT_FDIA (Habib et al., 2025). Does handling of duplicate records change measured detection "
    "performance? Results are specific to this dataset and these evaluation methods."
)

tab_data, tab_dup, tab_cmp, tab_weight, tab_cm = st.tabs(
    ["Dataset overview", "Duplicate audit", "Model comparison", "Class-weighting effect", "Confusion matrix"]
)

# ---------------------------------------------------------------- overview
with tab_data:
    total = int(labels["count"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{total:,}")
    c2.metric("Predictors", f"{int(dup['column_count']) - 1}")
    nat = int(labels.loc[labels["marker"] == "Natural", "count"].iloc[0])
    att = int(labels.loc[labels["marker"] == "Attack", "count"].iloc[0])
    c3.metric("Natural (negative class)", f"{nat:,}", f"{nat / total:.1%}", delta_color="off")
    c4.metric("Attack (positive class)", f"{att:,}", f"{att / total:.1%}", delta_color="off")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        bars = ax.bar(labels["marker"], labels["count"], color=["#4C78A8", "#F58518"])
        ax.set_ylabel("Records")
        ax.set_title("Class distribution")
        for b, v in zip(bars, labels["count"]):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom")
        st.pyplot(fig)
    with right:
        cols = load("audit_columns.csv")
        st.write("**Schema and missing values**")
        st.dataframe(cols, height=330, hide_index=True)
    st.info(
        "No missing values in any column. Every predictor is already numeric (the file stores categorical "
        "fields as numeric codes), so the pipeline imputes with the median and standardises."
    )
    for img, cap in [("feature_distributions.png", "Six highest-variance features (box plots)")]:
        if (OUTPUT_DIR / img).exists():
            st.image(str(OUTPUT_DIR / img), caption=cap)

# ---------------------------------------------------------------- duplicates
with tab_dup:
    st.subheader("How much duplication is there?")
    n = int(dup["row_count"])
    exact = int(dup["exact_duplicate_records"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Exact duplicate rows", f"{exact:,}", f"{exact / n:.1%} of all rows", delta_color="off")
    c2.metric("Unique predictor combinations", f"{int(dup['unique_predictor_combinations']):,}")
    c3.metric(
        "Conflicting-label combinations",
        f"{int(dup['predictor_combinations_with_conflicting_labels'])}",
        f"{int(dup['records_in_conflicting_predictor_combinations'])} rows",
        delta_color="off",
    )
    cats = [
        ("Exact duplicate rows", exact, "rows"),
        ("Rows in repeated predictor combinations", int(dup["repeated_predictor_rows"]), "rows"),
        ("Predictor combinations with conflicting labels", int(dup["predictor_combinations_with_conflicting_labels"]), "combinations"),
    ]
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.barh([c[0] for c in cats], [c[1] for c in cats], color=["#4C78A8", "#72B7B2", "#B279A2"])
    ax.invert_yaxis()
    for i, c in enumerate(cats):
        ax.text(c[1], i, f"  {c[1]:,} {c[2]}", va="center")
    ax.set_xlim(0, max(c[1] for c in cats) * 1.3)
    ax.set_xlabel("Count (unit shown on each bar)")
    st.pyplot(fig)
    st.warning(
        "The largest single predictor pattern repeats 2,508 times (all Attack, 16% of the data). "
        "A few very large patterns dominate the duplicate-aware split, which explains its volatility."
    )

# ---------------------------------------------------------------- comparison
with tab_cmp:
    st.subheader("Metric by split protocol")
    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    sel_models = c2.multiselect("Models", list(MODELS), default=list(MODELS), format_func=MODELS.get)
    sel_conds = st.multiselect(
        "Split protocols", list(CONDITIONS), default=list(CONDITIONS), format_func=CONDITIONS.get
    )
    if not sel_models or not sel_conds:
        st.info("Select at least one model and one split protocol.")
    else:
        df = results[results["model"].isin(sel_models) & results["condition"].isin(sel_conds)]
        summ = df.groupby(["condition", "model", "class_weighting"])[metric].agg(["mean", "std"]).reset_index()
        fig, axes = plt.subplots(1, len(sel_models), figsize=(5 * len(sel_models), 4), sharey=True, squeeze=False)
        xs = np.arange(len(sel_conds))
        for ax, m in zip(axes[0], sel_models):
            for k, (w, off) in enumerate([("unweighted", -0.18), ("weighted", 0.18)]):
                s = summ[(summ["model"] == m) & (summ["class_weighting"] == w)].set_index("condition").reindex(sel_conds)
                ax.bar(xs + off, s["mean"], 0.34, yerr=s["std"], capsize=4, color=COLORS[w], label=WEIGHTS[w])
            ax.set_xticks(xs)
            ax.set_xticklabels([SHORT[c] for c in sel_conds], rotation=20, ha="right")
            ax.set_title(MODELS[m])
            ax.grid(axis="y", alpha=0.3)
        axes[0][0].set_ylabel(METRICS[metric])
        axes[0][0].legend()
        fig.suptitle(f"{METRICS[metric]} (mean over 5 seeds, error bars = 1 std)")
        fig.tight_layout()
        st.pyplot(fig)

        table = summ.copy()
        table["condition"] = table["condition"].map(SHORT)
        table["model"] = table["model"].map(MODELS)
        table["class_weighting"] = table["class_weighting"].map(WEIGHTS)
        table.columns = ["Split protocol", "Model", "Weighting", "Mean", "Std"]
        st.dataframe(table.round(4), hide_index=True)

# ---------------------------------------------------------------- weighting
with tab_weight:
    st.subheader("Does class weighting change the results?")
    wm = st.radio("Metric", ["attack_recall", "false_positive_rate"], format_func=METRICS.get, horizontal=True)
    piv = results.groupby(["condition", "model", "class_weighting"])[wm].mean().unstack("class_weighting")
    piv["change"] = piv["weighted"] - piv["unweighted"]
    out = piv.reset_index()
    out["condition"] = out["condition"].map(SHORT)
    out["model"] = out["model"].map(MODELS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, (mk, ml) in zip(axes, MODELS.items()):
        for ck, cl in SHORT.items():
            r = piv.loc[(ck, mk)]
            ax.plot([0, 1], [r["unweighted"], r["weighted"]], marker="o", label=cl)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Unweighted", "Class-weighted"])
        ax.set_title(ml)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(METRICS[wm])
    axes[0].legend(title="Split protocol")
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Gradient boosting is weighted through per-sample weights, the other two via class_weight='balanced'.")
    st.dataframe(
        out.rename(columns={"condition": "Split protocol", "model": "Model", "unweighted": "Unweighted",
                            "weighted": "Class-weighted", "change": "Change"}).round(4),
        hide_index=True,
    )

# ---------------------------------------------------------------- confusion matrix
with tab_cm:
    st.subheader("Single-run confusion matrix")
    c1, c2, c3, c4 = st.columns(4)
    cond = c1.selectbox("Split protocol", list(CONDITIONS), format_func=SHORT.get, key="cm_c")
    mod = c2.selectbox("Model", list(MODELS), format_func=MODELS.get, key="cm_m")
    wt = c3.selectbox("Weighting", list(WEIGHTS), format_func=WEIGHTS.get, key="cm_w")
    seed = c4.selectbox("Seed", sorted(results["seed"].unique()), key="cm_s")
    row = results[(results["condition"] == cond) & (results["model"] == mod)
                  & (results["class_weighting"] == wt) & (results["seed"] == seed)].iloc[0]
    mat = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    left, right = st.columns([1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1], ["Pred. Natural", "Pred. Attack"])
        ax.set_yticks([0, 1], ["Actual Natural", "Actual Attack"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13)
        st.pyplot(fig)
    with right:
        st.metric("Attack recall", f"{row['attack_recall']:.4f}")
        st.metric("False-positive rate", f"{row['false_positive_rate']:.4f}")
        st.write(
            f"Train: {int(row['train_rows']):,} rows ({int(row['train_attack']):,} attack) | "
            f"Test: {int(row['test_rows']):,} rows ({int(row['test_attack']):,} attack)"
        )
        st.caption("One run only. Use the model-comparison tab for results averaged across seeds.")
