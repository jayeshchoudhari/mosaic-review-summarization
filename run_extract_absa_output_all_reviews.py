import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _safe_tag(s: str) -> str:
    # Make model/provider safe for filenames
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


def _load_registry(repo_root: Path) -> dict:
    registry_path = repo_root / "datasets" / "registry.json"
    with registry_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _run_step(cmd: list[str], env: dict) -> None:
    print(f"\n>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the extract-absa-output-all-reviews pipeline locally (no Valohai)."
    )
    parser.add_argument("--dataset", choices=["peersum", "space"], required=True)
    parser.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run id. If omitted, uses a timestamp (YYYYMMDD_HHMMSS).",
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="Use test split (test_df_all_reviews) instead of full dataset for evaluation.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    registry = _load_registry(repo_root)

    dataset_cfg = registry.get(args.dataset)
    if not dataset_cfg:
        raise ValueError(f"Dataset '{args.dataset}' not found in datasets/registry.json")

    # Use test split if --test-mode is enabled, otherwise use full dataset
    dataset_key = "test_df_all_reviews" if args.test_mode else "data_all_reviews"
    data_all_reviews_path = repo_root / dataset_cfg[dataset_key]
    if not data_all_reviews_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {data_all_reviews_path}")

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    model_tag = _safe_tag(args.model)
    provider_tag = _safe_tag(args.provider)

    run_dir = repo_root / "runs" / f"{run_id}_{args.dataset}_{provider_tag}_{model_tag}"
    step1_dir = run_dir / "step1_theme_constrained_opinion_extraction"
    step2_dir = run_dir / "step2_llm_output_validation"
    step3_dir = run_dir / "step3_process_llm_output_post_validation"
    for d in (step1_dir, step2_dir, step3_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Step 1 output filename matches existing convention (but stored locally)
    step1_out = step1_dir / f"extract_final_themes_output_{model_tag}_{args.dataset}.parquet"
    step2_out = step2_dir / f"validation_output_{model_tag}_{args.dataset}.parquet"
    step3_out = step3_dir / f"absa_output_{model_tag}_{args.dataset}.parquet"

    manifest = {
        "dataset": args.dataset,
        "provider": args.provider,
        "model": args.model,
        "resolved_inputs": {
            "data_all_reviews": str(data_all_reviews_path),
        },
        "outputs": {
            "step1_extract_final_themes_output": str(step1_out),
            "step2_validation_output": str(step2_out),
            "step3_absa_output": str(step3_out),
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    env = os.environ.copy()

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "theme_constrained_opinion_extraction.py"),
            "--data-all-reviews-path",
            str(data_all_reviews_path),
            "--datasetname",
            args.dataset,
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--output-dir",
            str(step1_dir),
        ],
        env=env,
    )

    if not step1_out.exists():
        raise FileNotFoundError(f"Step 1 did not produce expected output: {step1_out}")

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "llm_output_validation.py"),
            "--step1-output-path",
            str(step1_out),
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

    if not step2_out.exists():
        raise FileNotFoundError(f"Step 2 did not produce expected output: {step2_out}")

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "process_llm_output_post_validation.py"),
            "--step2-output-path",
            str(step2_out),
            "--datasetname",
            args.dataset,
            "--model",
            args.model,
            "--output-dir",
            str(step3_dir),
        ],
        env=env,
    )

    if not step3_out.exists():
        raise FileNotFoundError(f"Step 3 did not produce expected output: {step3_out}")

    print(f"\n✅ Pipeline complete. Final output: {step3_out}")
    print(f"Run artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

