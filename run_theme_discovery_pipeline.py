import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _safe_tag(s: str) -> str:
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
        description="Run the initial theme discovery pipeline locally (unconstrained_theme_generation -> theme_refinement_and_consolidation)."
    )
    parser.add_argument("--dataset", choices=["peersum", "space"], required=True)
    parser.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--sample-n", type=int, default=100, help="Sample N reviews in step1 (0 disables sampling).")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    registry = _load_registry(repo_root)
    dataset_cfg = registry.get(args.dataset)
    if not dataset_cfg:
        raise ValueError(f"Dataset '{args.dataset}' not found in datasets/registry.json")

    data_all_reviews_path = repo_root / dataset_cfg["data_all_reviews"]
    if not data_all_reviews_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {data_all_reviews_path}")

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    model_tag = _safe_tag(args.model)
    provider_tag = _safe_tag(args.provider)

    run_dir = repo_root / "runs" / f"{run_id}_theme_discovery_{args.dataset}_{provider_tag}_{model_tag}"
    step1_dir = run_dir / "step1_unconstrained_theme_generation"
    step2_dir = run_dir / "step2_theme_refinement_and_consolidation"
    for d in (step1_dir, step2_dir):
        d.mkdir(parents=True, exist_ok=True)

    step1_out = step1_dir / f"{args.dataset}_initial_theme_extraction_output.parquet"
    step2_out = step2_dir / "theme_counts.csv"

    env = os.environ.copy()

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "unconstrained_theme_generation.py"),
            "--input-data-path",
            str(data_all_reviews_path),
            "--output-dir",
            str(step1_dir),
            "--datasetname",
            args.dataset,
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--sample-n",
            str(args.sample_n),
        ],
        env=env,
    )

    if not step1_out.exists():
        raise FileNotFoundError(f"Step 1 did not produce expected output: {step1_out}")

    _run_step(
        [
            sys.executable,
            str(repo_root / "src" / "theme_refinement_and_consolidation.py"),
            "--initial-theme-output-path",
            str(step1_out),
            "--output-dir",
            str(step2_dir),
        ],
        env=env,
    )

    if not step2_out.exists():
        raise FileNotFoundError(f"Step 2 did not produce expected output: {step2_out}")

    print(f"\n✅ Pipeline complete. Theme counts: {step2_out}")
    print(f"Run artifacts: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

