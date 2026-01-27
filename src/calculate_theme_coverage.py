import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import plotly.express as px

from evaluators.theme_coverage_from_paper import ThemeCoverageFromPaperEvaluator


SPACE_6_THEMES = ['Cleanliness', 'Rooms', 'Location', 'Staff & Service', 'Food', 'Building & Facilities']


def extract_general_golden_summaries(
    space_golden_summary_df: pd.DataFrame,
    product_col: str = "productcode",
    gold_prefix: str = "gold_summaries_",
    target_theme: str = "general",
) -> pd.DataFrame:
    """
    Extract SPACE golden summaries for a specific theme (default: 'general') into long format.
    Output: [productcode, theme, version, golden_summary]
    """
    gold_cols = [c for c in space_golden_summary_df.columns if c.startswith(gold_prefix)]
    df = space_golden_summary_df.melt(
        id_vars=[product_col],
        value_vars=gold_cols,
        var_name="theme",
        value_name="golden_summary",
    )
    df["theme"] = df["theme"].str.replace(gold_prefix, "", regex=False)
    df = df.explode("golden_summary")
    df["version"] = df.groupby([product_col, "theme"]).cumcount() + 1
    df = df[df["theme"] == target_theme]
    return df[[product_col, "theme", "version", "golden_summary"]]


def run_step(
    product_summary_path: str,
    space_golden_summary_path: str,
    output_dir: str,
    model: str,
    max_workers: int = 12,
    show_plot: bool = False,
) -> Path:
    """
    SPACE deep-dive: compare how many SPACE themes are detected in golden summaries vs our product summaries.
    Uses paper-style theme identification prompts (one LLM call per theme).
    
    Args:
        product_summary_path: Path to generated product summaries
        space_golden_summary_path: Path to golden summaries
        output_dir: Directory to save results
        model: LLM model name
        max_workers: Number of parallel workers (each processes 6 themes in parallel)
        show_plot: Whether to display the plot
    
    Returns:
        Path to output CSV file
    """
    print("\n" + "="*60)
    print("📊 Theme Coverage Distribution Evaluation")
    print("="*60)
    
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔄 Loading data...")
    print(f"   Product summary: {product_summary_path}")
    product_summary_df = pd.read_parquet(product_summary_path)
    print(f"   ✅ Loaded {len(product_summary_df)} product summaries")
    
    print(f"   Golden summary: {space_golden_summary_path}")
    space_golden_summary_df = pd.read_parquet(space_golden_summary_path)
    print(f"   ✅ Loaded golden summaries for {len(space_golden_summary_df)} products")

    print(f"\n🔍 Extracting general golden summaries...")
    # Golden summaries (general)
    golden_general_df = extract_general_golden_summaries(space_golden_summary_df)
    print(f"   ✅ Extracted {len(golden_general_df)} general golden summaries")

    print(f"\n🤖 Initializing evaluator...")
    print(f"   Model: {model}")
    print(f"   Target themes: {', '.join(SPACE_6_THEMES)}")
    evaluator = ThemeCoverageFromPaperEvaluator(model=model, dataset_name="space", max_retries=3)
    print(f"   ✅ Evaluator initialized")

    def _eval_df(df: pd.DataFrame, summary_col: str, type_label: str, max_workers: int = 12) -> pd.DataFrame:
        """
        Evaluate summaries in parallel with product-level and theme-level parallelization.
        
        Args:
            df: DataFrame with summaries
            summary_col: Column name containing summary text
            type_label: Label for logging ('SPACE' or 'Ours')
            max_workers: Number of parallel product workers (each processes 6 themes in parallel)
        
        Returns:
            DataFrame with evaluation results
        """
        rows = df.to_dict(orient='records')
        results = []
        total = len(rows)
        
        print(f"\n   Processing {total} {type_label} summaries with {max_workers} parallel workers...")
        print(f"   (Each product processes 6 themes in parallel)")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all products for parallel processing
            future_to_row = {
                executor.submit(
                    evaluator.evaluate_single,
                    row[summary_col],
                    SPACE_6_THEMES
                ): row
                for row in rows
            }
            
            completed = 0
            for future in as_completed(future_to_row):
                row = future_to_row[future]
                completed += 1
                
                if completed % 10 == 0 or completed == total:
                    print(f"      Progress: {completed}/{total} summaries processed...")
                
                try:
                    _metrics, output = future.result()
                    yes_themes = json.loads(output["yes_themes"])
                    results.append({
                        "productcode": row["productcode"],
                        "version": row.get("version", "v1"),
                        "yes_themes": yes_themes,
                        "yes_theme_count": len(yes_themes),
                        "type_summary": type_label,
                    })
                except Exception as e:
                    print(f"      ❌ Error processing {row['productcode']}: {e}")
                    # Append empty result on error
                    results.append({
                        "productcode": row["productcode"],
                        "version": row.get("version", "v1"),
                        "yes_themes": [],
                        "yes_theme_count": 0,
                        "type_summary": type_label,
                    })
        
        print(f"   ✅ Completed {type_label} evaluation")
        return pd.DataFrame(results)

    print(f"\n📋 Evaluating SPACE golden summaries...")
    golden_out = _eval_df(golden_general_df, summary_col="golden_summary", type_label="SPACE", max_workers=max_workers)
    
    print(f"\n📋 Evaluating generated product summaries...")
    ours_out = _eval_df(product_summary_df, summary_col="product_summary", type_label="Ours", max_workers=max_workers)

    print(f"\n🔍 Filtering results...")
    # Keep behavior consistent with older deep-dive scripts
    original_count = len(ours_out)
    ours_out = ours_out[ours_out["productcode"] != "P19"]

    print(f"\n💾 Saving intermediate results...")
    golden_out.to_csv(out_dir / "golden_summary_llm_output.csv", index=False)
    ours_out.to_csv(out_dir / "product_summary_llm_output.csv", index=False)
    print(f"   ✅ Saved: golden_summary_llm_output.csv")
    print(f"   ✅ Saved: product_summary_llm_output.csv")

    print(f"\n📊 Computing theme count distributions...")
    def compute_theme_count_percent(df: pd.DataFrame, type_label: str) -> pd.DataFrame:
        dist = (
        df["yes_theme_count"]
        .value_counts(normalize=True)
            .rename_axis("yes_theme_count")
            .reset_index(name="percent")
        )
        dist["percent"] *= 100
        dist["type_summary"] = type_label
        return dist.sort_values("yes_theme_count")

    combined_df = pd.concat(
        [compute_theme_count_percent(ours_out, "Ours"), compute_theme_count_percent(golden_out, "SPACE")],
        ignore_index=True,
    )
    print(f"   ✅ Distribution computed")

    print(f"\n💾 Saving final results...")
    out_csv = out_dir / "theme_coverage_distribution.csv"
    combined_df.to_csv(out_csv, index=False)
    print(f"   ✅ CSV saved: {out_csv}")

    print(f"\n📈 Generating visualization...")
    combined_df["yes_theme_count_str"] = combined_df["yes_theme_count"].astype(str)
    fig = px.bar(
    combined_df,
        x="yes_theme_count_str",
        y="percent",
        color="type_summary",
        barmode="group",
        labels={"yes_theme_count_str": "Detected themes", "percent": "% of products", "type_summary": "Summary"},
    )
    html_path = out_dir / "theme_coverage_distribution.html"
    fig.write_html(str(html_path))
    print(f"   ✅ HTML plot saved: {html_path}")
    
    if show_plot:
        print(f"   📊 Displaying plot...")
        fig.show()

    print(f"\n{'='*60}")
    print(f"✅ Theme Coverage Evaluation Complete!")
    print(f"{'='*60}\n")

    return out_csv


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Calculate theme coverage distribution for product summaries (local runner, no Valohai).")
    ap.add_argument("--product-summary-path", required=True, help="Path to product summary parquet file (e.g., runs/.../step3_product_level_summary/product_summary_*.parquet)")
    ap.add_argument("--golden-summary-path", required=True, help="Path to golden summary parquet file (e.g., datasets/space_test_df_golden_summary.parquet)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--provider", choices=["openai", "togetherai"], required=True, help="LLM provider")
    ap.add_argument("--model", required=True, help="LLM model name")
    ap.add_argument("--max-workers", type=int, default=12, help="Number of parallel workers (each processes 6 themes in parallel). Default: 12")
    ap.add_argument("--show-plot", action="store_true", help="Display the theme coverage distribution plot")
    args = ap.parse_args()

    run_step(
        product_summary_path=args.product_summary_path,
        space_golden_summary_path=args.golden_summary_path,
        output_dir=args.output_dir,
        model=args.model,
        max_workers=args.max_workers,
        show_plot=args.show_plot,
    )

