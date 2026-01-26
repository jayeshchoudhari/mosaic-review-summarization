"""
Build flattened review dataset from SPACE golden summaries.

Running this script produces:
    flattened_df : pd.DataFrame

Inputs:
    - space_summ.json
    - space_summ_splits.txt
"""

import json
import pandas as pd
from typing import List, Dict

# -----------------------------
# Data loading
# -----------------------------

def load_space_summaries(json_path: str) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_split_file(split_path: str) -> pd.DataFrame:
    with open(split_path, "r", encoding="utf-8") as f:
        lines = f.read().strip().split("\n")

    data = [line.split("\t") for line in lines]
    df = pd.DataFrame(data, columns=["productcode", "data_type"])
    df["productcode"] = df["productcode"].astype(str)
    return df


# -----------------------------
# Transformations
# -----------------------------

def flatten_summaries(data: List[Dict]) -> pd.DataFrame:
    rows = []

    for entity in data:
        for aspect, summaries in entity["summaries"].items():
            for i, summary in enumerate(summaries):
                rows.append({
                    "productcode": entity["entity_id"],
                    "entity_name": entity["entity_name"],
                    "reviews": entity["reviews"],
                    "aspect": aspect,
                    "summary_index": i,
                    "summary_text": summary
                })

    return pd.DataFrame(rows)


def collate_aspect_summaries(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["productcode", "aspect", "summary_index"])
    df["summary_version"] = df["summary_index"] + 1

    def to_dict(sub):
        return {f"v{r.summary_version}": r.summary_text for _, r in sub.iterrows()}

    aspect_df = (
        df.groupby(["productcode", "aspect"])
        .apply(to_dict)
        .reset_index(name="golden_summary")
    )

    pivot_df = aspect_df.pivot(
        index="productcode",
        columns="aspect",
        values="golden_summary"
    ).reset_index()

    entity_info = (
        df.groupby("productcode")[["entity_name", "reviews"]]
        .first()
        .reset_index()
    )

    return pivot_df.merge(entity_info, on="productcode", how="left")


def build_flattened_reviews(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in df.iterrows():
        for review in row["reviews"]:
            review_id = review.get("review_id")

            for sentence in review["sentences"]:
                rows.append({
                    "productcode": row["productcode"],
                    "data_type": row["data_type"],
                    "review_id_original": review_id,
                    "sentence": sentence
                })

    flat = pd.DataFrame(rows)
    flat["reviewtext"] = (
        flat.groupby(["productcode", "review_id_original"])["sentence"]
        .transform(lambda x: " ".join(x))
    )

    return (
        flat[["productcode", "data_type", "review_id_original", "reviewtext"]]
        .drop_duplicates()
        .rename(columns={"review_id_original": "reviewid"})
    )


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    summaries = load_space_summaries("./public_datasets/space/space_summ.json")
    splits = load_split_file("./public_datasets/space/space_summ_splits.txt")

    summary_df = flatten_summaries(summaries)
    golden_df = collate_aspect_summaries(summary_df)

    golden_df = golden_df.merge(splits, on="productcode", how="left")

    flattened_df = build_flattened_reviews(golden_df)

    print(f"Final dataset shape: {flattened_df.shape}")
    return flattened_df


if __name__ == "__main__":
    flattened_df = main()