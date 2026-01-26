"""
Build SPACE test dataset.

Outputs:
    1. space_test_flat_df       (review-level)
    2. space_golden_summary_df  (product-level golden summaries)
"""

import pandas as pd
import jsonlines


# -----------------------------
# Load data
# -----------------------------

def load_space_test_jsonl(file_path: str) -> pd.DataFrame:
    samples = []
    with jsonlines.open(file_path) as reader:
        for line in reader:
            samples.append(line)

    df = pd.DataFrame(samples)
    df["productcode"] = "P" + (df.index + 1).astype(str)

    return df


# -----------------------------
# Explode reviews
# -----------------------------

def explode_reviews(df: pd.DataFrame) -> pd.DataFrame:
    df_exploded = df.explode("source_documents").reset_index(drop=True)

    df_exploded["reviewid"] = "R" + (df_exploded.index + 1).astype(str)

    df_exploded = df_exploded[
        [
            "productcode",
            "reviewid",
            "label",
            "source_documents",
            "gold_summaries_building",
            "gold_summaries_cleanliness",
            "gold_summaries_food",
            "gold_summaries_location",
            "gold_summaries_rooms",
            "gold_summaries_service",
            "gold_summaries_general",
        ]
    ]

    df_exploded.columns = [
        "productcode",
        "reviewid",
        "data_type",
        "reviewtext",
        "gold_summaries_building",
        "gold_summaries_cleanliness",
        "gold_summaries_food",
        "gold_summaries_location",
        "gold_summaries_rooms",
        "gold_summaries_service",
        "gold_summaries_general",
    ]

    return df_exploded


# -----------------------------
# Aggregate golden summaries
# -----------------------------

def build_golden_summary_df(df_exploded: pd.DataFrame) -> pd.DataFrame:
    return (
        df_exploded
        .groupby(["productcode", "data_type"], as_index=False)
        .agg({
            "gold_summaries_building": "max",
            "gold_summaries_cleanliness": "max",
            "gold_summaries_food": "max",
            "gold_summaries_location": "max",
            "gold_summaries_rooms": "max",
            "gold_summaries_service": "max",
            "gold_summaries_general": "max",
        })
    )


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    file_path = "./public_datasets/space/space_test.jsonl"

    space_test_df = load_space_test_jsonl(file_path)
    space_test_all_reviews_df = explode_reviews(space_test_df)
    space_test_golden_summary_df = build_golden_summary_df(space_test_all_reviews_df)

    print(f"Products: {space_test_df['productcode'].nunique()}")
    print(f"Review-level rows: {space_test_all_reviews_df.shape}")
    print(f"Golden summary rows: {space_test_golden_summary_df.shape}")

    return space_test_all_reviews_df, space_test_golden_summary_df


if __name__ == "__main__":
    space_test_all_reviews_df, space_test_golden_summary_df = main()