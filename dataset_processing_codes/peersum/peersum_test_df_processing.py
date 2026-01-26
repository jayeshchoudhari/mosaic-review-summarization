"""
Build PeerSum (Lapata paper) test dataset.

Outputs:
    1. peersum_test_flat_df
    2. all_reviews_per_prod
"""

import pandas as pd
import jsonlines


# -----------------------------
# Data loading
# -----------------------------

def load_peersum_test_jsonl(file_path: str) -> pd.DataFrame:
    samples = []
    with jsonlines.open(file_path) as reader:
        for line in reader:
            samples.append(line)

    df = pd.DataFrame(samples).reset_index(drop=True)

    # Create synthetic product IDs
    df["productcode"] = [f"p{i+1}" for i in range(len(df))]

    return df


# -----------------------------
# Transformations
# -----------------------------

def explode_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Explode source_documents so each row corresponds to one review.
    """
    df_exploded = df.explode("source_documents").reset_index(drop=True)

    df_exploded["reviewid"] = [f"r{i+1}" for i in range(len(df_exploded))]

    df_exploded = df_exploded[
        ["productcode", "reviewid", "meta_review", "source_documents", "label"]
    ]

    df_exploded.columns = [
        "productcode",
        "reviewid",
        "golden_summary",
        "reviewtext",
        "data_type",
    ]

    return df_exploded


def collate_reviews_per_product(df: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate all reviews per product into a single text block.
    """
    return (
        df.groupby(["productcode", "golden_summary"], as_index=False)
          .agg({"reviewtext": lambda x: "\n".join(x)})
    )


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    file_path = "./public_datasets/peersum_lapata_paper/peermeta_test.jsonl"

    peersum_test_df = load_peersum_test_jsonl(file_path)
    peersum_test_all_reviews_df = explode_reviews(peersum_test_df)
    peersum_test_golden_summary_df = collate_reviews_per_product(peersum_test_all_reviews_df)

    print(f"Flat review-level DF shape: {peersum_test_all_reviews_df.shape}")
    print(f"Product-level review DF shape: {peersum_test_golden_summary_df.shape}")

    return peersum_test_all_reviews_df, peersum_test_golden_summary_df


if __name__ == "__main__":
    peersum_test_all_reviews_df, peersum_test_golden_summary_df = main()