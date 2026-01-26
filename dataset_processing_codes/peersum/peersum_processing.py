"""
Build flattened PeerSum review dataset.

Running this script produces:
    peersum_final_df : pd.DataFrame

Source:
    https://huggingface.co/datasets/oaimli/PeerSum
"""

import pandas as pd
from datasets import load_dataset


# -----------------------------
# Data loading
# -----------------------------

def load_peersum_splits():
    peersum_all = load_dataset("oaimli/PeerSum", split="all")

    train = peersum_all.filter(lambda s: s["label"] == "train")
    val = peersum_all.filter(lambda s: s["label"] == "val")
    test = peersum_all.filter(lambda s: s["label"] == "test")

    return (
        train.to_pandas(),
        val.to_pandas(),
        test.to_pandas()
    )


# -----------------------------
# Transformations
# -----------------------------

def select_core_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        [
            "paper_id",
            "meta_review",
            "review_ids",
            "review_writers",
            "review_contents",
        ]
    ]


def explode_reviews(df: pd.DataFrame, dataset_type: str) -> pd.DataFrame:
    """
    Explode review contents so that each row corresponds to one review.
    """
    df = df.explode(["review_ids", "review_contents"]).reset_index(drop=True)

    df = df.rename(columns={"review_contents": "reviewtext"})

    # Rename columns to match unified schema
    df.columns = [
        "productcode",
        "golden_summary",
        "reviewid",
        "review_writers",
        "reviewtext",
    ]

    df = df[
        ["productcode", "reviewid", "reviewtext", "review_writers", "golden_summary"]
    ]

    df["data_type"] = dataset_type

    return df


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    train_df, val_df, test_df = load_peersum_splits()

    train_df = explode_reviews(select_core_columns(train_df), "train")
    val_df = explode_reviews(select_core_columns(val_df), "validation")
    test_df = explode_reviews(select_core_columns(test_df), "test")

    peersum_final_df = (
        pd.concat([train_df, val_df, test_df])
        .reset_index(drop=True)
    )

    print(f"Final PeerSum dataset shape: {peersum_final_df.shape}")
    print(f"Unique reviews: {peersum_final_df['reviewid'].nunique()}")

    return peersum_final_df


if __name__ == "__main__":
    peersum_final_df = main()