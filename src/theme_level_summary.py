import pandas as pd
import os
import time
import numpy as np

#taking care of warnings
import warnings
warnings.filterwarnings("ignore")

import logging
import json
from utils.project_utils import llm_model_call
# Removed Pydantic imports since we're using json_object response format
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from pathlib import Path

logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")

# No longer need Pydantic schema since we're using json_object response format

# Function to extract summary (legacy - for backward compatibility)
def extract_summary(json_str):
    """
    Extract summary text from JSON string response.
    
    Args:
        json_str (str): JSON string containing the summary response
    
    Returns:
        str: Extracted summary text, or empty string if extraction fails
    """
    try:
        data = json.loads(json_str)
        return data.get("summary", None)
    except Exception as e:
        return None

def _safe_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


def summarize_opinions_parallel(df, system_prompt, user_prompt, model: str, provider: str, max_threads=64):
    """
    Generate theme-level summaries for opinions using parallel processing with LLM.
    
    Args:
        df (pandas.DataFrame): DataFrame containing opinion data with columns:
                              productcode, data_type, theme, sentiment, opinion
        system_prompt (str): System prompt for the LLM summarization
        user_prompt (str): User prompt template for the LLM summarization
        max_threads (int): Maximum number of threads for parallel processing (default: 64)
    
    Returns:
        tuple: (theme_summary_df, skipped_themes_df)
            - theme_summary_df: DataFrame with generated summaries including data_type
            - skipped_themes_df: DataFrame with skipped themes (below opinion threshold), or None if no themes skipped
    """
    
    # Worker function
    def process_group(group_data):
        product, theme, data_type, opinions_with_sentiment, clustering_performed, count_positive_opinions, count_negative_opinions, count_neutral_opinions, pct_positive, pct_negative, original_opinion_count = group_data
        
        # Count total opinions used for this theme summary
        # opinion_count = len(opinions_with_sentiment)
        
        # Note: Threshold check removed - filtering happens upstream before parallel processing
        
        # Organize opinions by sentiment: positive first, then negative
        positive_opinions = []
        negative_opinions = []
        
        for item in opinions_with_sentiment:
            opinion = item['opinion']
            sentiment = item['sentiment']
            
            if sentiment == 'positive':
                positive_opinions.append(opinion)
            elif sentiment == 'negative':
                negative_opinions.append(opinion)
        
        # Combine positive opinions first, then negative opinions
        all_opinions = positive_opinions + negative_opinions
        opinions_text = "\n".join(all_opinions)
        
        # Recalculate counts and percentages based on opinions actually used (pos + neg only)
        # This excludes neutral opinions which are not used in the theme summary
        count_positive_opinions = len(positive_opinions)
        count_negative_opinions = len(negative_opinions)
        total_opinions_used = count_positive_opinions + count_negative_opinions
        
        if total_opinions_used > 0:
            pct_positive = (count_positive_opinions / total_opinions_used) * 100
            pct_negative = (count_negative_opinions / total_opinions_used) * 100
        else:
            pct_positive = 0
            pct_negative = 0
        
        max_retries = 2
        
        # Step 1: Summary generation with retry for LLM failures only
        for attempt in range(max_retries):
            try:
                user_prompt_formatted = user_prompt.format(
                    placeholder=opinions_text,
                    # count_of_opinions=total_opinions_used,
                    # perc_positive_opinions=pct_positive,
                    # perc_negative_opinions=pct_negative
                )
                _, raw_output, token_usage_this_call = llm_model_call(system_prompt, user_prompt_formatted, model, provider)
                
                if raw_output is None:
                    raise Exception("LLM call returned None response")
                
                summary_text = extract_summary(raw_output)
                if summary_text is None:
                    raise Exception("Failed to extract summary from LLM response")
                
                # Summary generation successful, break retry loop
                print(f"✅ SUCCESS: Summary generated for {product} x {theme} (attempt {attempt + 1})")
                break
                
            except Exception as e:
                # Enhanced error logging
                logging.error(f"❌ ERROR for {product} x {theme} (attempt {attempt + 1})")
                logging.error(f"   Error type: {type(e).__name__}")
                logging.error(f"   Raw output: {raw_output}")
                logging.error(f"   Error message: {str(e)}")
                
                # Also print to console for immediate visibility
                print(f"❌ ERROR for {product} x {theme} (attempt {attempt + 1}): {e}")
                print(f"   Error type: {type(e).__name__}")
                print(f"   Opinions text length: {len(opinions_text) if opinions_text else 'None'}")
                
                if attempt == max_retries - 1:
                    summary_text = None
                    raw_output = None
                    token_usage_this_call = {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "api_calls": 0,
                        "cached_tokens": 0
                    }
                else:
                    time.sleep(1)  # Wait 1 second before retry
        
        return {
            "productcode": product,
            "data_type": data_type,
            "theme": theme,
            "opinion_count": total_opinions_used,
            "opinions_text": opinions_text,
            "theme_summary": summary_text,
            "raw_output": raw_output,
            "count_positive_opinions": count_positive_opinions,
            "count_negative_opinions": count_negative_opinions,
            "count_neutral_opinions": count_neutral_opinions,
            "pct_positive": pct_positive,
            "pct_negative": pct_negative,
            "original_opinion_count": original_opinion_count,
            "clustering_performed": clustering_performed,
            "token_usage_this_iteration": token_usage_this_call
        }
    
    # Prepare groups
    groups = []
    for (product, theme, data_type), group in df.groupby(['productcode', 'theme', 'data_type']):
        # Extract clustering_performed: True if any sentiment had clustering, default to False if column missing
        if 'clustering_performed' in group.columns:
            clustering_performed = group['clustering_performed'].any()  # True if any sentiment had clustering
        else:
            clustering_performed = False  # Default to False if column doesn't exist
        
        # Extract sentiment statistics (these are the same for all rows in the group)
        count_positive_opinions = group['count_positive_opinions'].iloc[0]
        count_negative_opinions = group['count_negative_opinions'].iloc[0]
        count_neutral_opinions = group['count_neutral_opinions'].iloc[0]
        pct_positive = group['pct_positive'].iloc[0]
        pct_negative = group['pct_negative'].iloc[0]
        original_opinion_count = group['original_opinion_count'].iloc[0]
        
        groups.append((
            product, theme, data_type, group[['opinion', 'sentiment']].to_dict('records'), 
            clustering_performed,
            count_positive_opinions, count_negative_opinions, count_neutral_opinions,
            pct_positive, pct_negative, original_opinion_count
        ))
    
    results = []
    skipped_results = []
    
    # Parallel processing
    num_threads = min(max_threads, len(groups))
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_group = {executor.submit(process_group, group): group for group in groups}
        for future in as_completed(future_to_group):
            result = future.result()
            if result.get("skipped", False):
                skipped_results.append(result)
            else:
                results.append(result)
    
    # Log summary statistics
    print(f"\n{'='*60}")
    print(f"📊 THEME SUMMARY GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"✅ Summaries generated: {len(results)}")
    print(f"📈 Total themes processed: {len(results) + len(skipped_results)}")
    print(f"{'='*60}\n")
    
    return pd.DataFrame(results), pd.DataFrame(skipped_results) if skipped_results else None


def _run_theme_level_summary(
    review_themes_data: pd.DataFrame,
    dataset_name: str,
    provider: str,
    model: str,
    output_dir: Path,
    space_top6_only: bool,
    count_themes_used_for_product_summary: int,
) -> None:
    if dataset_name == 'space':
        # filtering for only those 6 themes that are present in SPACE dataset
        if space_top6_only:
            SPACE_6_THEMES = ['Cleanliness', 'Rooms', 'Location', 'Staff & Service', 'Food', 'Building & Facilities']
            review_themes_data_final = review_themes_data[review_themes_data['theme'].isin(SPACE_6_THEMES)]
        else:
            # Select top N themes per product based on opinion_count (no minimum threshold)
            opinion_count_per_theme = review_themes_data.groupby(
                ['productcode', 'data_type', 'theme'], as_index=False
            ).size().rename(columns={'size': 'opinion_count'})
            top_n = count_themes_used_for_product_summary
            opinion_count_per_theme['rank'] = opinion_count_per_theme.groupby('productcode')['opinion_count'].rank(
                ascending=False,
                method='first'
            )
            top_n_themes = opinion_count_per_theme[opinion_count_per_theme['rank'] <= top_n]
            review_themes_data_final = review_themes_data.merge(
                top_n_themes[['productcode', 'data_type', 'theme']],
                on=['productcode', 'data_type', 'theme'],
                how='inner'
            )
    else:
        # PeerSum: filter to 5 main themes
        PEERSUM_5_THEMES = ['Advancement', 'Novelty', 'Clarity', 'Compliance', 'Soundness']
        review_themes_data_final = review_themes_data[review_themes_data['theme'].isin(PEERSUM_5_THEMES)]

    # Read prompts
    with open(f'prompts/{dataset_name}/theme_summary/{dataset_name}_theme_summary_system_prompt_from_paper.txt', 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    with open(f'prompts/{dataset_name}/theme_summary/{dataset_name}_theme_summary_user_prompt.txt', 'r', encoding='utf-8') as f:
        user_prompt = f.read()

    max_threads = 32 if provider == "togetherai" else 64
    theme_summary_df, _skipped_themes_df = summarize_opinions_parallel(
        review_themes_data_final,
        system_prompt,
        user_prompt,
        model=model,
        provider=provider,
        max_threads=max_threads
    )

    theme_summary_df['summary_word_count'] = theme_summary_df['theme_summary'].apply(
        lambda x: len(x.split()) if pd.notna(x) and x is not None else 0
    )

    # Token usage aggregation (optional)
    if 'token_usage_this_iteration' in theme_summary_df.columns:
        total_input_tokens = 0
        total_output_tokens = 0
        total_total_tokens = 0
        total_api_calls = 0
        total_cached_tokens = 0

        for _, row in theme_summary_df.iterrows():
            token_usage = row['token_usage_this_iteration']
            if isinstance(token_usage, dict):
                total_input_tokens += token_usage.get('input_tokens', 0)
                total_output_tokens += token_usage.get('output_tokens', 0)
                total_total_tokens += token_usage.get('total_tokens', 0)
                total_api_calls += token_usage.get('api_calls', 0)
                total_cached_tokens += token_usage.get('cached_tokens', 0)

        token_usage_df = pd.DataFrame([{
            'total_input_tokens': total_input_tokens,
            'total_output_tokens': total_output_tokens,
            'total_total_tokens': total_total_tokens,
            'total_api_calls': total_api_calls,
            'total_cached_tokens': total_cached_tokens
        }])
        token_usage_df.to_csv(output_dir / 'token_usage_theme_level_summary.csv', index=False)

    model_name_safe = _safe_tag(model)
    out_path = output_dir / f'product_theme_summary_{model_name_safe}_{dataset_name}.parquet'
    theme_summary_df.to_parquet(out_path, index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Theme-level summary generation (local runner, no Valohai).")
    ap.add_argument("--opinion-clustering-input-path", required=True, help="Path to opinion_clustering_with_cluster_*.parquet")
    ap.add_argument("--datasetname", choices=["peersum", "space"], required=True)
    ap.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--space-dynamic-topn", action="store_true", help="If set (SPACE only), pick top-N themes per product instead of fixed 6.")
    ap.add_argument("--count-themes-used-for-product-summary", type=int, default=6)
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read clustered output
    review_themes_data = pd.read_parquet(args.opinion_clustering_input_path)
    review_themes_data = review_themes_data[review_themes_data['data_type'] == 'test']
    print("📖 Reading clustered opinion data")
    print("Shape of input data", review_themes_data.shape)
    review_themes_data = review_themes_data[review_themes_data['sentiment'].isin(['positive', 'negative'])]
    print("Shape of input data after filtering for positive and negative sentiments", review_themes_data.shape)

    _run_theme_level_summary(
        review_themes_data=review_themes_data,
        dataset_name=args.datasetname,
        provider=args.provider,
        model=args.model,
        output_dir=output_dir,
        space_top6_only=(not args.space_dynamic_topn),
        count_themes_used_for_product_summary=args.count_themes_used_for_product_summary,
    )