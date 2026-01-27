import pandas as pd
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import plotly.express as px
from utils.project_utils import llm_model_call
import argparse
from pathlib import Path

def process_and_extract_golden_theme_summary(
    space_golden_summary_df: pd.DataFrame,
    product_col: str = "productcode",
    gold_prefix: str = "gold_summaries_",
    exclude_themes: tuple[str, ...] = ("general",),
) -> pd.DataFrame:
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
    if exclude_themes:
        df = df[~df["theme"].isin(exclude_themes)]
    return df[[product_col, "theme", "version", "golden_summary"]]


def extract_score_from_llm_output(text: str):
    try:
        data = json.loads(text)
        return data.get("score", None)
    except Exception:
        return None


def process_row_score(row, system_prompt, user_prompt_template, model, provider, run_number=1):
    theme_summary = row.get("golden_summary") or row.get("theme_summary")
    user_prompt = user_prompt_template.format(theme_summary=theme_summary)
    _, raw_output, _ = llm_model_call(system_prompt, user_prompt, model=model, provider=provider)
    score = extract_score_from_llm_output(raw_output) if raw_output else None
    
    result = {
        "productcode": row["productcode"],
        "theme": row["theme"],
        "score": score,
        "run_number": run_number,
    }
    if "version" in row:
        result["version"] = row["version"]
    return result


def run_score_extraction(df, system_prompt, user_prompt_template, model, provider="openai", max_workers=64, number_of_repeat_runs=1):
    all_results = []
    rows = df.to_dict(orient="records")

    for run in range(1, number_of_repeat_runs + 1):
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(process_row_score, row, system_prompt, user_prompt_template, model, provider, run_number=run)
                for row in rows
            ]
            for fut in as_completed(futures):
                all_results.append(fut.result())

    out = pd.DataFrame(all_results)
    cols = ["productcode", "theme"]
    if "version" in df.columns:
        cols.append("version")
    cols += ["score", "run_number"]
    return out[cols]


def compute_space_score_distribution(df: pd.DataFrame, score_col="score", bins=None, labels=None, type_label="SPACE") -> pd.DataFrame:
    if bins is None:
        bins = [0, 20, 50, 80, 100]
    if labels is None:
        labels = ["<20", "20-50", "50-80", ">80"]

    prod_summary_sentiment_score = df.groupby(["productcode", "theme"], as_index=False).agg({"score": "mean"})
    prod_summary_sentiment_score["score_bin"] = pd.cut(
        prod_summary_sentiment_score[score_col],
        bins=bins,
        labels=labels,
        right=False,
    )

    score_counts = (
        prod_summary_sentiment_score["score_bin"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    score_counts.columns = ["score_bin", "count"]
    total = score_counts["count"].sum()
    score_counts["percent"] = (score_counts["count"] / total) * 100 if total else 0.0
    score_counts["type"] = type_label
    return score_counts


def run_step(
    theme_summary_path: str,
    space_golden_summary_path: str,
    output_dir: str,
    model: str,
    provider: str,
    number_of_repeat_runs: int = 3,
    max_workers: int = 64,
    show_plot: bool = False,
) -> Path:
    print("\n" + "="*60)
    print("📊 Sentiment Score Distribution Evaluation")
    print("="*60)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n🔄 Loading data...")
    print(f"   Theme summary: {theme_summary_path}")
    theme_summary = pd.read_parquet(theme_summary_path)
    print(f"   ✅ Loaded {len(theme_summary)} theme summaries")
    
    print(f"   Golden summary: {space_golden_summary_path}")
    space_golden_summary_df = pd.read_parquet(space_golden_summary_path)
    print(f"   ✅ Loaded golden summaries for {len(space_golden_summary_df)} products")

    print(f"\n🔍 Filtering and mapping SPACE themes...")
    original_count = len(theme_summary)
    # filter/map SPACE 6 themes
    theme_summary = theme_summary[theme_summary["theme"].isin([
        "Cleanliness", "Location", "Staff & Service", "Rooms", "Food", "Building & Facilities"
    ])].copy()
    theme_summary["theme"] = theme_summary["theme"].map({
        "Cleanliness": "cleanliness",
        "Building & Facilities": "building",
        "Food": "food",
        "Location": "location",
        "Staff & Service": "service",
        "Rooms": "rooms",
    })
    print(f"   ✅ Filtered {original_count} → {len(theme_summary)} theme summaries (6 SPACE themes)")

    print(f"\n🔄 Processing golden summaries...")
    golden_theme_summary_df = process_and_extract_golden_theme_summary(space_golden_summary_df)
    golden_theme_summary_df = golden_theme_summary_df[~((golden_theme_summary_df["productcode"] == "P19") & (golden_theme_summary_df["theme"] == "food"))]
    print(f"   ✅ Extracted {len(golden_theme_summary_df)} theme-level golden summaries")

    print(f"\n📝 Loading prompts...")
    # prompts
    with open("prompts/space/space_deep_dive/space_product_summary_sentiment_score_system_prompt.txt", "r", encoding="utf-8") as f:
        system_prompt = f.read()
    with open("prompts/space/space_deep_dive/space_product_summary_sentiment_score_user_prompt.txt", "r", encoding="utf-8") as f:
        user_prompt = f.read()
    print(f"   ✅ Loaded sentiment score prompts")

    print(f"\n🤖 Running sentiment extraction on SPACE golden summaries...")
    print(f"   Model: {model} | Provider: {provider}")
    print(f"   Repeat runs: {number_of_repeat_runs} | Max workers: {max_workers}")
    print(f"   Processing {len(golden_theme_summary_df)} summaries...")
    space_data_output = run_score_extraction(
        golden_theme_summary_df,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt,
        model=model,
        provider=provider,
        max_workers=max_workers,
        number_of_repeat_runs=number_of_repeat_runs,
    )
    print(f"   ✅ Completed SPACE sentiment extraction")
    
    print(f"\n🤖 Running sentiment extraction on generated summaries...")
    print(f"   Processing {len(theme_summary)} summaries...")
    our_theme_summary_output = run_score_extraction(
        theme_summary,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt,
        model=model,
        provider=provider,
        max_workers=max_workers,
        number_of_repeat_runs=number_of_repeat_runs,
    )
    print(f"   ✅ Completed generated summaries sentiment extraction")

    print(f"\n📊 Computing sentiment score distributions...")
    space_score_counts = compute_space_score_distribution(space_data_output, type_label="SPACE")
    our_score_counts = compute_space_score_distribution(our_theme_summary_output, type_label="Ours")
    final_df = pd.concat([our_score_counts, space_score_counts], ignore_index=True)
    print(f"   ✅ Distribution computed")

    print(f"\n📊 Computing sentiment score distributions...")
    space_score_counts = compute_space_score_distribution(space_data_output, type_label="SPACE")
    our_score_counts = compute_space_score_distribution(our_theme_summary_output, type_label="Ours")
    final_df = pd.concat([our_score_counts, space_score_counts], ignore_index=True)
    print(f"   ✅ Distribution computed")

    print(f"\n💾 Saving results...")
    out_csv = output_path / "sentiment_score_distribution.csv"
    final_df.to_csv(out_csv, index=False)
    print(f"   ✅ CSV saved: {out_csv}")

    print(f"\n📈 Generating visualization...")
    fig = px.bar(
    final_df,
        x="score_bin",
        y="percent",
        color="type",
        barmode="group",
        color_discrete_map={"SPACE": "#EF553B", "Ours": "#636EFA"},
        labels={"score_bin": "Sentiment Score Range", "percent": "% of Themes", "type": "Dataset"},
    )
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    fig.update_yaxes(range=[0, 100], showgrid=False, zeroline=False)
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linewidth=1, linecolor="black", mirror=True)
    fig.update_yaxes(showline=True, linewidth=1, linecolor="black", mirror=True)

    html_path = output_path / "sentiment_score_distribution.html"
    fig.write_html(str(html_path))
    print(f"   ✅ HTML plot saved: {html_path}")
    
    if show_plot:
        print(f"   📊 Displaying plot...")
        fig.show()

    print(f"\n{'='*60}")
    print(f"✅ Sentiment Score Evaluation Complete!")
    print(f"{'='*60}\n")
    
    return out_csv


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Calculate sentiment score distribution for theme summaries (local runner, no Valohai).")
    ap.add_argument("--theme-summary-path", required=True, help="Path to theme summary parquet file (e.g., runs/.../step2_theme_level_summary/product_theme_summary_*.parquet)")
    ap.add_argument("--golden-summary-path", required=True, help="Path to golden summary parquet file (e.g., datasets/space_test_df_golden_summary.parquet)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--number-of-repeat-runs", type=int, default=3, help="Number of times to run sentiment extraction per summary for robustness")
    ap.add_argument("--max-workers", type=int, default=64, help="Max parallel workers for LLM calls")
    ap.add_argument("--show-plot", action="store_true", help="Display the sentiment distribution plot")
    args = ap.parse_args()

    run_step(
        theme_summary_path=args.theme_summary_path,
        space_golden_summary_path=args.golden_summary_path,
        output_dir=args.output_dir,
        model=args.model,
        provider=args.provider,
        number_of_repeat_runs=args.number_of_repeat_runs,
        max_workers=args.max_workers,
        show_plot=args.show_plot,
    )