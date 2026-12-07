"""checks how the tree models make decisions

run this after randomforest.py since it borrows the split and model helper stuff
it makes the importance tables shap stuff and port ablation files in output/
"""
import time
from pathlib import Path

# make plots just save to files instead of trying to open windows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from randomforest import (DATA_PATH, LABEL_COLUMN, OUTPUT_DIR, SEEDS, binary_labels, build_model,
                          compute_metrics, make_split)

PROTOCOLS = {"full_data": "Random split", "group_aware": "Group-aware split"}
SHAP_ROWS = 600          # this many test rows is enough and keeps shap from taking forever
PORTS = ["src_port", "dst_port"]


def feature_group(name: str) -> str:
    # try to bucket the network features into something easier to read
    for prefix, group in [("http_", "HTTP"), ("dns_", "DNS"), ("ssl_", "SSL")]:
        if name.startswith(prefix):
            return group
    return "Connection"


def fit(model_name, train, seed, drop=()):
    # drop whatever features that are tested and train a fresh model
    X = train.drop(columns=[LABEL_COLUMN] + list(drop))
    y = binary_labels(train[LABEL_COLUMN])
    cols = X.columns.tolist()
    model = build_model(model_name, "unweighted", seed, cols)
    model.fit(X, y)
    return model, cols


def attack_shap(classifier, X):
    """gets shap values for attack predictions as a rows by features table"""
    values = shap.TreeExplainer(classifier).shap_values(X)
    if isinstance(values, list):   # older shap packages give one array for each class
        return np.asarray(values[1])
    values = np.asarray(values)
    return values[:, :, 1] if values.ndim == 3 else values


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    features = [c for c in data.columns if c != LABEL_COLUMN]
    # collect results while the script loops over splits, seeds, models
    impurity, permutation, shap_rows = [], [], []
    saved = {}
    start = time.time()

    for protocol, protocol_label in PROTOCOLS.items():
        for seed in SEEDS:
            train, test = make_split(data, protocol, seed)
            X_test = test.drop(columns=LABEL_COLUMN)
            y_test = binary_labels(test[LABEL_COLUMN])
            for model_name in ["random_forest", "gradient_boosting"]:
                model, cols = fit(model_name, train, seed)
                clf = model.named_steps["classifier"]
                if model_name == "random_forest":
                    # random forest already keeps a built in impurity based score
                    impurity += [{"protocol": protocol, "seed": seed, "feature": f, "importance": v}
                                 for f, v in zip(cols, clf.feature_importances_)]
                # shuffle one feature at a time and see how much f1 drops
                perm = permutation_importance(model, X_test, y_test, scoring="f1", n_repeats=5,
                                              random_state=seed, n_jobs=-1)
                permutation += [{"protocol": protocol, "seed": seed, "model": model_name, "feature": f,
                                 "importance": m} for f, m in zip(cols, perm.importances_mean)]
                sample = X_test.sample(min(SHAP_ROWS, len(X_test)), random_state=seed)
                scaled = model.named_steps["preprocessing"].transform(sample)
                values = attack_shap(clf, scaled)
                shap_rows += [{"protocol": protocol, "seed": seed, "model": model_name, "feature": f,
                               "mean_abs_shap": v} for f, v in zip(cols, np.abs(values).mean(axis=0))]
                # keep one seed and split so we can make the plots later
                if seed == SEEDS[0] and protocol == "full_data":
                    saved[model_name] = (values, scaled)
                print(f"{protocol:42s} seed {seed} {model_name:18s} {time.time() - start:6.0f}s", flush=True)

    imp = pd.DataFrame(impurity); per = pd.DataFrame(permutation); sh = pd.DataFrame(shap_rows)
    # save the raw importance results before building the summaries
    imp.to_csv(OUTPUT_DIR / "importance_impurity.csv", index=False)
    per.to_csv(OUTPUT_DIR / "importance_permutation.csv", index=False)
    sh.to_csv(OUTPUT_DIR / "importance_shap.csv", index=False)

    # make a summary across seeds for the random split and rank by random forest shap
    rows = {}
    for label, frame, col, extra in [("RF impurity", imp, "importance", None),
                                     ("RF permutation (F1 drop)", per, "importance", "random_forest"),
                                     ("RF mean |SHAP|", sh, "mean_abs_shap", "random_forest"),
                                     ("GB mean |SHAP|", sh, "mean_abs_shap", "gradient_boosting")]:
        sub = frame[frame["protocol"] == "full_data"]
        if extra:
            sub = sub[sub["model"] == extra]
        g = sub.groupby("feature")[col].agg(["mean", "std"])
        rows[label + " mean"] = g["mean"]; rows[label + " std"] = g["std"]
    summary = pd.DataFrame(rows).sort_values("RF mean |SHAP| mean", ascending=False)
    summary.insert(0, "group", [feature_group(f) for f in summary.index])
    summary.round(5).to_csv(OUTPUT_DIR / "importance_summary.csv", index_label="feature")

    # add up shap by feature group for the random forest
    group = sh[sh["model"] == "random_forest"].assign(group=lambda d: d["feature"].map(feature_group))
    group = (group.groupby(["protocol", "seed", "group"])["mean_abs_shap"].sum().reset_index()
             .groupby(["protocol", "group"])["mean_abs_shap"].agg(["mean", "std"]).reset_index())
    group["share"] = group["mean"] / group.groupby("protocol")["mean"].transform("sum")
    group.round(5).to_csv(OUTPUT_DIR / "importance_by_group.csv", index=False)

    # port ablation: retrain with and without src_port and dst_port for all splits
    ablation = []
    for protocol in ["full_data", "unique_records_only", "group_aware"]:
        for seed in SEEDS:
            train, test = make_split(data, protocol, seed)
            y_test = binary_labels(test[LABEL_COLUMN])
            for model_name in ["logistic_regression", "random_forest", "gradient_boosting"]:
                for variant, drop in [("all features", ()), ("ports removed", PORTS)]:
                    model, cols = fit(model_name, train, seed, drop)
                    pred = model.predict(test[cols])
                    ablation.append({"protocol": protocol, "seed": seed, "model": model_name,
                                     "features": variant, **compute_metrics(y_test, pred)})
    pd.DataFrame(ablation).to_csv(OUTPUT_DIR / "port_ablation.csv", index=False)

    # make shap plots for both tree models and one simple top features bar chart
    for model_name, (values, scaled) in saved.items():
        plt.figure(figsize=(8, 6))
        shap.summary_plot(values, pd.DataFrame(scaled, columns=features), max_display=12, show=False)
        plt.title(f"SHAP summary ({model_name.replace('_', ' ')}, random split, seed {SEEDS[0]})")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"shap_summary_{model_name}.png", dpi=150)
        plt.close()
    np.savez_compressed(OUTPUT_DIR / "shap_values_seed42.npz", **{k: v[0] for k, v in saved.items()})
    top = summary.head(10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top.index[::-1], top["RF mean |SHAP| mean"][::-1], xerr=top["RF mean |SHAP| std"][::-1], color="#4C78A8")
    ax.set_xlabel("Mean |SHAP| for the Attack class (mean over 5 seeds, bars = 1 std)")
    ax.set_title("Top 10 features, random forest, random split")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "shap_importance_bar.png", dpi=150); plt.close(fig)
    print(summary.head(12).to_string())
    print(group.to_string(index=False))


if __name__ == "__main__":
    main()
