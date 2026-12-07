"""streamlit dashboard for spotting false data injection attacks in iiot traffic

run with streamlit run app.py from the project root
this app needs the tables models and processed data made by the scripts in src
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
MODEL_DIR = ROOT / "model"
RAW_PATH = ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "UKMNCT_IIoT_FDIA_processed.csv"

CONDITIONS = {
    "full_data": "Random split (all records)",
    "unique_records_only": "Random split (unique records only)",
    "group_aware": "Group-aware split (identical feature vectors kept together)",
}
SHORT = {"full_data": "Random", "unique_records_only": "Unique records", "group_aware": "Group-aware"}
MODELS = {"logistic_regression": "Logistic regression", "random_forest": "Random forest",
          "gradient_boosting": "Gradient boosting"}
WEIGHTS = {"unweighted": "Unweighted", "weighted": "Class-weighted"}
METRICS = {"attack_recall": "Attack recall", "false_positive_rate": "False-positive rate",
           "precision": "Attack precision", "f1": "F1-score", "accuracy": "Accuracy"}
COLORS = {"unweighted": "#4C78A8", "weighted": "#E45756"}

st.set_page_config(page_title="FDIA detection in IIoT traffic", layout="wide")

# keep charts from stretching across the whole page
st.markdown("""
<style>
[data-testid="stImage"] img,
[data-testid="stImage"] canvas,
[data-testid="stArrowVegaLiteChart"],
[data-testid="stPlotlyChart"] {
    max-width: 700px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load(path: str) -> pd.DataFrame:
    file = Path(path)
    if not file.exists():
        st.error(f"Missing {file.name}. Follow the run order in README.md (step 'Run the analysis scripts').")
        st.stop()
    return pd.read_csv(file)


@st.cache_resource
def load_model(name: str):
    """loads a saved model and retrains it if the saved file cannot be opened"""
    path = MODEL_DIR / f"fdia_{name}.joblib"
    try:
        return joblib.load(path)
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.compose import ColumnTransformer
        train = processed[processed["split_seed42"] == "train"]
        clf = (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1) if name == "random_forest"
               else GradientBoostingClassifier(n_estimators=100, random_state=42))
        prep = ColumnTransformer([("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                                        ("scaler", StandardScaler())]), FEATURES)], remainder="drop")
        model = Pipeline([("preprocessing", prep), ("classifier", clf)])
        return model.fit(train[FEATURES], train["label_binary"])


def out(name: str) -> pd.DataFrame:
    # handy shortcut for grabbing csv files from the output folder
    return load(str(OUTPUT_DIR / name))


# load the summary and processed data once when the app starts
labels = out("label_counts.csv")
audit = out("repeated_record_audit.csv").set_index("metric")["value"]
results = out("model_evaluation_results.csv")
processed = load(str(PROCESSED_PATH))
FEATURES = [c for c in processed.columns if c not in ("marker", "label_binary", "pattern_id", "pattern_size", "split_seed42")]

st.title("Spotting false data injection attacks in IIoT traffic")
st.caption("Explores how repeated records and the train test split affect model performance and which features the models use most")

# dataset explorer tab
tabs = st.tabs(["1 Dataset explorer", "2 Preprocessing", "3 Repeated records", "4 Model comparison",
                "5 Class weighting", "6 Feature importance and SHAP", "7 Try a trained model", "8 Confusion matrix"])

with tabs[0]:
    total = int(labels["count"].sum())
    nat = int(labels.loc[labels["marker"] == "Natural", "count"].iloc[0])
    att = int(labels.loc[labels["marker"] == "Attack", "count"].iloc[0])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{total:,}")
    c2.metric("Predictors", f"{int(audit['column_count']) - 1}")
    c3.metric("Natural (negative class)", f"{nat:,}", f"{nat / total:.1%}", delta_color="off")
    c4.metric("Attack (positive class)", f"{att:,}", f"{att / total:.1%}", delta_color="off")

    st.subheader("Browse the data")
    f1, f2 = st.columns([1, 2])
    cls = f1.multiselect("Class", ["Attack", "Natural"], default=["Attack", "Natural"])
    cols = f2.multiselect("Columns to show", FEATURES, default=["proto", "service", "conn_state", "dst_port", "src_port"])
    view = processed[processed["marker"].isin(cls)][["marker"] + cols]
    st.dataframe(view.head(500), hide_index=True, height=300)
    st.caption(f"{len(view):,} rows match; the first 500 are shown.")
    st.download_button("Download the processed dataset (CSV)", processed.to_csv(index=False).encode(),
                       "UKMNCT_IIoT_FDIA_processed.csv", "text/csv")

    left, right = st.columns(2)
    with left:
        st.write("**Schema and missing values**")
        st.dataframe(out("audit_columns.csv"), height=300, hide_index=True)
    with right:
        st.write("**Value ranges and sparsity (every column lies within 0 to 1)**")
        st.dataframe(out("feature_value_summary.csv"), height=300, hide_index=True)

    st.write("**Distribution of one feature by class**")
    feat = st.selectbox("Feature", FEATURES, index=FEATURES.index("dst_port"))
    fig, ax = plt.subplots(figsize=(7, 3))
    for name, colour in [("Natural", "#4C78A8"), ("Attack", "#F58518")]:
        ax.hist(processed.loc[processed["marker"] == name, feat], bins=40, alpha=0.6, label=name, color=colour)
    ax.set_xlabel(feat); ax.set_ylabel("Records"); ax.legend()
    st.pyplot(fig, use_container_width=False)

# preprocessing tab
with tabs[1]:
    st.subheader("How the data was prepared")
    st.dataframe(pd.DataFrame([
        ["1", "Audit schema, labels, missing values", "Confirms Attack/Natural labels and numeric types before modelling", "No missing values found"],
        ["2", "Label to 0/1 (Attack = 1)", "Attack is the class we want to detect (positive class)", "8,688 Natural / 6,737 Attack"],
        ["3", "Split first (80/20, stratified, seeds 42-46)", "Stops information from the test set leaking into training", "Three split protocols, see tab 3"],
        ["4", "Median imputation, fitted on training data", "Safeguard only: nothing is missing", "No values changed"],
        ["5", "Standardisation, fitted on training data", "Logistic regression is scale-sensitive; trees are unaffected", "Applied to all models for consistency"],
        ["6", "All 30 predictors kept, no feature engineering", "Keeps results comparable with Potharaju et al. (2026)", "Port features tested separately in tab 6"],
        ["7", "No rows removed in the main analysis", "Repeated records can be real repeated traffic, so they are kept", "Unique-records split used only as a sensitivity check"],
    ], columns=["Step", "Action", "Why", "Outcome"]), hide_index=True)
    st.write("**The three evaluation protocols**")
    st.dataframe(out("evaluation_split_summary.csv"), hide_index=True)
    st.write("**See what standardisation does to one feature (training split, seed 42)**")
    feat = st.selectbox("Feature to standardise", FEATURES, index=FEATURES.index("src_port"), key="scale_feat"
    )
    train_vals = processed.loc[processed["split_seed42"] == "train", feat]
    scaled = (train_vals - train_vals.mean()) / (train_vals.std(ddof=0) or 1)
    a, b = st.columns(2)
    for col, vals, title in [(a, train_vals, "Before (stored values)"), (b, scaled, "After standardisation")]:
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        ax.hist(vals, bins=40, color="#4C78A8"); ax.set_title(title)
        col.pyplot(fig, use_container_width=False)
    st.caption(f"Mean {train_vals.mean():.3f} and standard deviation {train_vals.std(ddof=0):.3f} become 0 and 1.")

# repeated records tab
with tabs[2]:
    st.subheader("Many records share exactly the same feature values")
    n = int(audit["row_count"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows identical to an earlier row", f"{int(audit['repeated_record_occurrences']):,}",
              f"{audit['repeated_record_occurrences'] / n:.1%} of rows", delta_color="off")
    c2.metric("Distinct feature vectors", f"{int(audit['unique_predictor_combinations']):,}")
    c3.metric("Feature vectors with conflicting labels", f"{int(audit['predictor_combinations_with_conflicting_labels'])}",
              f"{int(audit['records_in_conflicting_predictor_combinations'])} rows", delta_color="off")
    st.info("These are treated as repeated observations of similar network events, not as data errors. The released "
            "file has no timestamp, address or flow identifier, so separate events can collapse to the same vector. "
            "That is an interpretation, not something the dataset documentation states.")
    a, b = st.columns(2)
    with a:
        st.write("**How often does each feature vector occur?**")
        st.dataframe(out("repeated_record_sizes.csv"), hide_index=True)
    with b:
        st.write("**By class**")
        st.dataframe(out("repeated_by_class.csv"), hide_index=True)
    st.write("**The ten largest repeated feature vectors**")
    st.dataframe(out("top_repeated_patterns.csv"), hide_index=True)
    st.warning("One vector repeats 2,508 times (all Attack, 16% of the data). Whichever fold contains it dominates "
               "the group-aware test results, which explains that protocol's volatility.")

# model comparison tab
with tabs[3]:
    st.subheader("Metric by split protocol")
    c1, c2 = st.columns([1, 2])
    metric = c1.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    sel_models = c2.multiselect("Models", list(MODELS), default=list(MODELS), format_func=MODELS.get)
    sel_conds = st.multiselect("Split protocols", list(CONDITIONS), default=list(CONDITIONS), format_func=CONDITIONS.get)
    if not sel_models or not sel_conds:
        st.info("Select at least one model and one split protocol.")
    else:
        df = results[results["model"].isin(sel_models) & results["condition"].isin(sel_conds)]
        summ = df.groupby(["condition", "model", "class_weighting"])[metric].agg(["mean", "std"]).reset_index()
        table = summ.copy()
        table["Result (mean ± std)"] = table.apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1)
        table["condition"] = table["condition"].map(SHORT)
        table["model"] = table["model"].map(MODELS)
        table["class_weighting"] = table["class_weighting"].map(WEIGHTS)
        st.dataframe(table[["condition", "model", "class_weighting", "Result (mean ± std)"]]
                     .rename(columns={"condition": "Split protocol", "model": "Model", "class_weighting": "Weighting"}),
                     hide_index=True)
        fig, axes = plt.subplots(1, len(sel_models), figsize=(min(4.2 * len(sel_models), 12), 3.6), sharey=True, squeeze=False)
        xs = np.arange(len(sel_conds))
        for ax, m in zip(axes[0], sel_models):
            for w, off in [("unweighted", -0.18), ("weighted", 0.18)]:
                s = summ[(summ["model"] == m) & (summ["class_weighting"] == w)].set_index("condition").reindex(sel_conds)
                ax.bar(xs + off, s["mean"], 0.34, yerr=s["std"], capsize=4, color=COLORS[w], label=WEIGHTS[w])
            ax.set_xticks(xs); ax.set_xticklabels([SHORT[c] for c in sel_conds], rotation=20, ha="right")
            ax.set_title(MODELS[m]); ax.grid(axis="y", alpha=0.3)
        axes[0][0].set_ylabel(METRICS[metric]); axes[0][0].legend()
        fig.suptitle(f"{METRICS[metric]} (mean over 5 seeds, error bars = 1 std)")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)

# class weighting tab
with tabs[4]:
    st.subheader("What difference does class weighting make?")
    wm = st.radio("Metric", ["attack_recall", "false_positive_rate"], format_func=METRICS.get, horizontal=True)
    piv = results.groupby(["condition", "model", "class_weighting"])[wm].mean().unstack("class_weighting")
    piv["change"] = piv["weighted"] - piv["unweighted"]
    table = piv.reset_index()
    table["condition"] = table["condition"].map(SHORT)
    table["model"] = table["model"].map(MODELS)
    st.dataframe(table.rename(columns={"condition": "Split protocol", "model": "Model", "unweighted": "Unweighted",
                                       "weighted": "Class-weighted", "change": "Change"}).round(4), hide_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (mk, ml) in zip(axes, MODELS.items()):
        for ck, cl in SHORT.items():
            r = piv.loc[(ck, mk)]
            ax.plot([0, 1], [r["unweighted"], r["weighted"]], marker="o", label=cl)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Unweighted", "Class-weighted"]); ax.set_title(ml); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(METRICS[wm]); axes[0].legend(title="Split protocol")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    st.caption("Gradient boosting is weighted with per-sample weights; the others use class_weight='balanced'.")

# feature importance and shap tab
with tabs[5]:
    st.subheader("Which features do the models rely on?")
    summary = out("importance_summary.csv")
    st.write("**Top features by three methods (random split, mean and standard deviation over 5 seeds)**")
    top_n = st.slider("Rows to show", 5, 30, 12)
    st.dataframe(summary.head(top_n).round(4), hide_index=True)
    st.caption("Impurity importance is built into random forests and can favour features with many distinct values. "
               "Permutation importance is the drop in F1 when a feature is shuffled in the test set. SHAP values are "
               "average absolute contributions to the Attack score (probability units for random forest, log-odds for "
               "gradient boosting, so compare rankings, not sizes).")
    a, b = st.columns(2)
    with a:
        st.write("**Share of SHAP importance by feature group**")
        st.dataframe(out("importance_by_group.csv").round(4), hide_index=True)
    with b:
        st.image(str(OUTPUT_DIR / "shap_importance_bar.png"), caption="Top 10 features, random forest, SHAP")
    shap_model = st.radio("SHAP summary plot", ["random_forest", "gradient_boosting"], format_func=MODELS.get, horizontal=True)
    img = OUTPUT_DIR / f"shap_summary_{shap_model}.png"
    if img.exists():
        st.image(str(img), width=700)
    st.write("**What happens if the two port features are removed?** (unweighted, mean over 5 seeds)")
    ab = out("port_ablation.csv")
    ab = ab.groupby(["protocol", "model", "features"])[["attack_recall", "false_positive_rate", "accuracy"]].mean().round(4).reset_index()
    ab["protocol"] = ab["protocol"].map(SHORT); ab["model"] = ab["model"].map(MODELS)
    st.dataframe(ab, hide_index=True)
    st.caption("Large drops mean the models lean on port values. This shows association, not that ports are 'cheating': "
               "ports are legitimate network features, but repeated port combinations may identify recurring traffic.")

# try a trained model tab
with tabs[6]:
    st.subheader("Try a trained model on a new record")
    st.write("Both models were trained using the seed-42 random split. Choose a test record to see how the model responds to it.")
    c1, c2 = st.columns([1, 2])
    model_name = c1.selectbox("Model", ["random_forest", "gradient_boosting"], format_func=MODELS.get)
    test_rows = processed[processed["split_seed42"] == "test"].reset_index()
    kind = c2.radio("Show test records that are", ["Any", "Attack", "Natural"], horizontal=True)
    pool = test_rows if kind == "Any" else test_rows[test_rows["marker"] == kind]
    pick = st.number_input("Record number within the selection", 0, len(pool) - 1, 0)
    row = pool.iloc[int(pick)]
    st.write(f"Original row index in the CSV: **{int(row['index'])}**. True label: **{row['marker']}**.")

    st.write("Optionally change the values of the most influential features, then see how the prediction moves.")
    top_features = out("importance_summary.csv")["feature"].head(5).tolist()
    sliders = st.columns(len(top_features))
    values = row[FEATURES].astype(float).copy()
    for col, f in zip(sliders, top_features):
        values[f] = col.slider(f, 0.0, 1.0, float(row[f]), 0.001, key=f"s_{f}")
    model = load_model(model_name)
    x = pd.DataFrame([values[FEATURES]])
    prob = float(model.predict_proba(x)[0, 1])
    pred = "Attack" if prob >= 0.5 else "Natural"
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted class", pred)
    m2.metric("Probability of Attack", f"{prob:.3f}")
    m3.metric("Correct?", "Yes" if pred == row["marker"] else "No",
              "(sliders changed)" if not np.allclose(values[FEATURES].values, row[FEATURES].astype(float).values) else "")
    try:
        import shap
        scaled = model.named_steps["preprocessing"].transform(x)
        sv = shap.TreeExplainer(model.named_steps["classifier"]).shap_values(scaled)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        sv = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        top = pd.Series(sv, index=FEATURES).sort_values(key=np.abs, ascending=False).head(8)[::-1]
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.barh(top.index, top.values, color=["#E45756" if v > 0 else "#4C78A8" for v in top.values])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("SHAP contribution (red pushes toward Attack, blue toward Natural)")
        st.pyplot(fig, use_container_width=False)
    except Exception as exc:
        # shap might not work but the prediction is still okay
        st.caption(f"SHAP explanation unavailable ({exc}).")
    info = pd.read_json(MODEL_DIR / "model_info.json", typ="series")
    st.caption(f"Held-out test performance of this model on the seed-42 split: "
               f"attack recall {info[model_name]['attack_recall']:.4f}, false-positive rate {info[model_name]['false_positive_rate']:.4f}.")

# confusion matrix tab
with tabs[7]:
    st.subheader("Single-run confusion matrix")
    c1, c2, c3, c4 = st.columns(4)
    cond = c1.selectbox("Split protocol", list(CONDITIONS), format_func=SHORT.get, key="cm_c")
    mod = c2.selectbox("Model", list(MODELS), format_func=MODELS.get, key="cm_m")
    wt = c3.selectbox("Weighting", list(WEIGHTS), format_func=WEIGHTS.get, key="cm_w")
    seed = c4.selectbox("Seed", sorted(results["seed"].unique()), key="cm_s")
    row = results[(results["condition"] == cond) & (results["model"] == mod)
                  & (results["class_weighting"] == wt) & (results["seed"] == seed)].iloc[0]
    mat = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks([0, 1], ["Predicted Natural", "Predicted Attack"]); ax.set_yticks([0, 1], ["Actual Natural", "Actual Attack"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(mat[i, j]):,}", ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13)
        st.pyplot(fig, use_container_width=False)
    with right:
        st.metric("Attack recall", f"{row['attack_recall']:.4f}")
        st.metric("False-positive rate", f"{row['false_positive_rate']:.4f}")
        st.write(f"Train: {int(row['train_rows']):,} rows ({int(row['train_attack']):,} attack) | "
                 f"Test: {int(row['test_rows']):,} rows ({int(row['test_attack']):,} attack)")
        st.caption("One run only. Use tab 4 for results averaged across seeds.")
