import argparse
import csv
import logging
from pathlib import Path

import pandas as pd

from evaluators import (
    calculate_alignscore,
    calculate_geval,
    calculate_rouge_f1,
    calculate_theme_coverage_from_paper,
)


def _safe_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


def run_step(
    dataset_name: str,
    model_name: str,
    product_summary_path: str,
    golden_summary_path: str,
    output_dir: str,
    data_all_reviews_path: str | None = None,
    alignscore_checkpoint_path: str | None = None,
    theme_coverage_eval_model: str = "gpt-4o-mini-2024-07-18",
    geval_model: str = "gpt-4o-mini-2024-07-18",
    run_alignscore: bool = True,
    run_theme_coverage: bool = True,
    run_geval: bool = True,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = _safe_tag(model_name)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler()],
    )

    product_summary_df = pd.read_parquet(product_summary_path)
    golden_summary_df = pd.read_parquet(golden_summary_path)

    # Normalize golden summary column naming
    if dataset_name == "space":
        golden_summary_df = golden_summary_df[["productcode", "gold_summaries_general"]].rename(
            columns={"gold_summaries_general": "golden_summary"}
        )

    # ----------------
    # ROUGE
    # ----------------
    logging.info("Running ROUGE-F1 evaluation...")
    rouge_results_df = calculate_rouge_f1(product_summary_df, golden_summary_df, dataset_name)
    rouge_results_df.to_csv(
        out_dir / f"rouge_scores_by_product_{model_tag}_{dataset_name}.csv",
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
    )

    rouge_summary_df = rouge_results_df.groupby("data_type", as_index=False).agg(
        rouge1_f1=("rouge1_f1", "mean"),
        rouge2_f1=("rouge2_f1", "mean"),
        rougel_f1=("rougel_f1", "mean"),
    )
    rouge_summary_df["mean_rouge_f1"] = (
        rouge_summary_df["rouge1_f1"] + rouge_summary_df["rouge2_f1"] + rouge_summary_df["rougel_f1"]
    ) / 3.0
    rouge_summary_df["product_count"] = rouge_results_df.groupby("data_type").size().values
    rouge_summary_df.to_csv(out_dir / f"rouge_summary_by_data_type_{model_tag}_{dataset_name}.csv", index=False)

    final_summary_df = rouge_summary_df.copy()

    # ----------------
    # AlignScore (optional)
    # ----------------
    if run_alignscore:
        if not data_all_reviews_path or not alignscore_checkpoint_path:
            raise ValueError("AlignScore requires --data-all-reviews-path and --alignscore-checkpoint-path")

        all_reviews_df = pd.read_parquet(data_all_reviews_path)
        all_reviews_df = (
            all_reviews_df.groupby("productcode", as_index=False)
            .agg({"reviewtext": lambda x: " ".join(x)})
            .rename(columns={"reviewtext": "all_source_reviews"})
        )

        logging.info("Running AlignScore evaluation...")
        alignscore_results_df = calculate_alignscore(
            product_summary_df,
            golden_summary_df,
            all_reviews_df,
            alignscore_checkpoint_path,
            dataset_name,
        )
        alignscore_results_df.to_csv(
            out_dir / f"alignscore_scores_by_product_{model_tag}_{dataset_name}.csv",
            index=False,
            quoting=csv.QUOTE_ALL,
            escapechar="\\",
        )

        alignscore_summary_df = alignscore_results_df.groupby("data_type", as_index=False).agg(
            mean_alignscore_r=("alignscore_r", "mean"),
            mean_alignscore_m=("alignscore_m", "mean"),
        )
        final_summary_df = pd.merge(final_summary_df, alignscore_summary_df, on="data_type", how="inner")

    # ----------------
    # Theme coverage (paper method) (optional)
    # ----------------
    if run_theme_coverage:
        logging.info("Running theme coverage (paper method) evaluation...")
        cfg = {"datasetname": dataset_name, "theme_coverage_eval_model": theme_coverage_eval_model}
        theme_cov_df, theme_cov_reason_df = calculate_theme_coverage_from_paper(product_summary_df, cfg)

        theme_cov_df.to_csv(
            out_dir / f"theme_coverage_scores_by_product_{model_tag}_{dataset_name}.csv",
            index=False,
            quoting=csv.QUOTE_ALL,
            escapechar="\\",
        )
        theme_cov_reason_df.to_csv(
            out_dir / "theme_coverage_reasoning.csv",
            index=False,
            quoting=csv.QUOTE_ALL,
            escapechar="\\",
        )

        theme_cov_summary_df = theme_cov_df.groupby("data_type", as_index=False).agg(
            mean_theme_coverage_f1=("theme_coverage_f1", "mean"),
            mean_theme_coverage_precision=("theme_coverage_precision", "mean"),
            mean_theme_coverage_recall=("theme_coverage_recall", "mean"),
        )
        final_summary_df = pd.merge(final_summary_df, theme_cov_summary_df, on="data_type", how="inner")

    # ----------------
    # G-Eval (optional; requires OpenAI key)
    # ----------------
    if run_geval:
        if not data_all_reviews_path:
            raise ValueError("G-Eval requires --data-all-reviews-path")

        all_reviews_df = pd.read_parquet(data_all_reviews_path)
        all_reviews_df = (
            all_reviews_df.groupby("productcode", as_index=False)
            .agg({"reviewtext": lambda x: " ".join(x)})
            .rename(columns={"reviewtext": "all_source_reviews"})
        )

        logging.info("Running G-Eval evaluation...")
        geval_cfg = {"geval_model": geval_model}
        geval_results_df = calculate_geval(product_summary_df, all_reviews_df, geval_cfg, dataset_name)
        geval_results_df.to_csv(
            out_dir / f"geval_scores_by_product_{model_tag}_{dataset_name}.csv",
            index=False,
            quoting=csv.QUOTE_ALL,
            escapechar="\\",
        )

        geval_summary_df = geval_results_df.groupby("data_type", as_index=False).agg(
            mean_geval_score=("geval_score", "mean")
        )
        final_summary_df = pd.merge(final_summary_df, geval_summary_df, on="data_type", how="inner")

    out_path = out_dir / f"evaluation_summary_by_data_type_{model_tag}_{dataset_name}.csv"
    final_summary_df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Product summary evaluation (local runner, no Valohai).")
    ap.add_argument("--datasetname", choices=["peersum", "space"], required=True)
    ap.add_argument("--modelname", required=True)
    ap.add_argument("--product-summary-path", required=True)
    ap.add_argument("--golden-summary-path", required=True)
    ap.add_argument("--output-dir", required=True)

    ap.add_argument("--data-all-reviews-path", default=None)
    ap.add_argument("--alignscore-checkpoint-path", default=None)

    ap.add_argument("--theme-coverage-eval-model", default="gpt-4o-mini-2024-07-18")
    ap.add_argument("--geval-model", default="gpt-4o-mini-2024-07-18")

    ap.add_argument("--skip-alignscore", action="store_true")
    ap.add_argument("--skip-theme-coverage", action="store_true")
    ap.add_argument("--skip-geval", action="store_true")
    args = ap.parse_args()

    out = run_step(
        dataset_name=args.datasetname,
        model_name=args.modelname,
        product_summary_path=args.product_summary_path,
        golden_summary_path=args.golden_summary_path,
        output_dir=args.output_dir,
        data_all_reviews_path=args.data_all_reviews_path,
        alignscore_checkpoint_path=args.alignscore_checkpoint_path,
        theme_coverage_eval_model=args.theme_coverage_eval_model,
        geval_model=args.geval_model,
        run_alignscore=(not args.skip_alignscore),
        run_theme_coverage=(not args.skip_theme_coverage),
        run_geval=(not args.skip_geval),
    )
    print(f"✅ Wrote evaluation summary: {out}")
