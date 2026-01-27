import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _safe_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


def _run_step(cmd: list[str], env: dict) -> None:
    print(f"\n>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the review-summary pipeline locally (opinion_clustering -> theme_level_summary -> product_level_summary)."
    )
    parser.add_argument("--dataset", choices=["peersum", "space"], required=True)
    parser.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--absa-output-path",
        required=True,
        help="Path to ABSA output parquet produced by run_extract_absa_output_all_reviews.py (step3 absa_output_*.parquet).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run id. If omitted, uses a timestamp (YYYYMMDD_HHMMSS).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    absa_output_path = Path(args.absa_output_path)
    if not absa_output_path.exists():
        raise FileNotFoundError(f"Missing ABSA output file: {absa_output_path}")

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    model_tag = _safe_tag(args.model)
    provider_tag = _safe_tag(args.provider)

    run_dir = repo_root / "runs" / f"{run_id}_review_summary_{args.dataset}_{provider_tag}_{model_tag}"
    step1_dir = run_dir / "step1_opinion_clustering"
    step2_dir = run_dir / "step2_theme_level_summary"
    step3_dir = run_dir / "step3_product_level_summary"
    for d in (step1_dir, step2_dir, step3_dir):
        d.mkdir(parents=True, exist_ok=True)

    step1_out_with_cluster = step1_dir / f"opinion_clustering_with_cluster_{model_tag}_{args.dataset}.parquet"
    step2_out_theme_summary = step2_dir / f"product_theme_summary_{model_tag}_{args.dataset}.parquet"
    step3_out_product_summary = step3_dir / f"product_summary_{model_tag}_{args.dataset}.parquet"

    env = os.environ.copy()

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "opinion_clustering.py"),
            "--theme-extraction-output-path",
            str(absa_output_path),
            "--datasetname",
            args.dataset,
            "--model",
            args.model,
            "--output-dir",
            str(step1_dir),
        ],
        env=env,
    )
    if not step1_out_with_cluster.exists():
        raise FileNotFoundError(f"Step 1 did not produce expected output: {step1_out_with_cluster}")

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "theme_level_summary.py"),
            "--opinion-clustering-input-path",
            str(step1_out_with_cluster),
            "--datasetname",
            args.dataset,
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--output-dir",
            str(step2_dir),
        ],
        env=env,
    )
    if not step2_out_theme_summary.exists():
        raise FileNotFoundError(f"Step 2 did not produce expected output: {step2_out_theme_summary}")

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "product_level_summary.py"),
            "--theme-summary-path",
            str(step2_out_theme_summary),
            "--datasetname",
            args.dataset,
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--output-dir",
            str(step3_dir),
        ],
        env=env,
    )
    if not step3_out_product_summary.exists():
        raise FileNotFoundError(f"Step 3 did not produce expected output: {step3_out_product_summary}")

    print(f"\n✅ Pipeline complete. Final output: {step3_out_product_summary}")
    print(f"Run artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

