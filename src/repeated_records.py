"""Characterise repeated identical-feature records (what they are, not whether to delete them).

Outputs (output/): feature_value_summary.csv, repeated_record_sizes.csv,
repeated_by_class.csv, top_repeated_patterns.csv
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "UKMNCT_IIoT_FDIA.csv"
OUTPUT_DIR = PROJECT_ROOT / "output"
LABEL_COLUMN = "marker"
# main features to look at
KEY_FEATURES = ["proto", "service", "conn_state", "dst_port", "src_port", "http_method", "dns_qtype", "ssl_version"]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    features = [c for c in data.columns if c != LABEL_COLUMN]

    # 1. value ranges: are the stored values raw or already scaled/encoded?
    # check min max and how many zeros to see if things are standardised
    summary = pd.DataFrame(
        {
            "min": data[features].min(),
            "max": data[features].max(),
            "distinct_values": data[features].nunique(),
            "share_zero": (data[features] == 0).mean().round(4),
        }
    ).reset_index(names="feature")
    summary.to_csv(OUTPUT_DIR / "feature_value_summary.csv", index=False)

    # 2. group rows that share every predictor value
    # ngroup just assigns an id to each unique combination
    data["pattern_id"] = data.groupby(features, sort=False).ngroup()
    # count how many rows have the same pattern id
    data["pattern_size"] = data.groupby("pattern_id")["pattern_id"].transform("size")

    # set up bins to categorise how big the repeated patterns are
    bins = [0, 1, 2, 5, 10, 50, 100, data["pattern_size"].max()]
    labels = ["1 (appears once)", "2", "3-5", "6-10", "11-50", "51-100", ">100"]
    per_pattern = data.groupby("pattern_id").agg(size=("pattern_size", "first"))
    per_pattern["size_band"] = pd.cut(per_pattern["size"], bins=bins, labels=labels)
    
    # count how many patterns fall into each bin and how many total rows that covers
    sizes = (
        per_pattern.groupby("size_band", observed=False)
        .agg(patterns=("size", "size"), rows=("size", "sum"))
        .reset_index()
    )
    sizes["share_of_rows"] = (sizes["rows"] / len(data)).round(4)
    sizes.to_csv(OUTPUT_DIR / "repeated_record_sizes.csv", index=False)

    # 3. by class - do attacks repeat more than natural traffic?
    by_class = (
        data.groupby(LABEL_COLUMN)
        .apply(
            lambda x: pd.Series(
                {
                    "rows": len(x),
                    "distinct_patterns": x["pattern_id"].nunique(),
                    "rows_in_repeated_patterns": int((x["pattern_size"] > 1).sum()),
                    "share_in_repeated_patterns": round((x["pattern_size"] > 1).mean(), 4),
                    "top10_patterns_share_of_class": round(x["pattern_id"].value_counts().head(10).sum() / len(x), 4),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    by_class.to_csv(OUTPUT_DIR / "repeated_by_class.csv", index=False)

    # 4. ten largest patterns with their key feature values
    # grab the ids of the top 10 biggest patterns
    top_ids = data["pattern_id"].value_counts().head(10).index
    rows = []
    for rank, pid in enumerate(top_ids, start=1):
        block = data[data["pattern_id"] == pid]
        first = block.iloc[0] # just grab the first row to see the feature values
        rows.append(
            {"rank": rank, "rows": len(block), "label": block[LABEL_COLUMN].mode().iloc[0],
             "share_of_dataset": round(len(block) / len(data), 4),
             **{c: round(float(first[c]), 4) for c in KEY_FEATURES}}
        )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "top_repeated_patterns.csv", index=False)

    print(summary.to_string(index=False))
    print(sizes.to_string(index=False))
    print(by_class.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()