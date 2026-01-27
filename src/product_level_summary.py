import pandas as pd
#taking care of warnings
import warnings
warnings.filterwarnings("ignore")
import logging
import os
from utils.project_utils import calculate_openai_cost, llm_model_call
# Removed Pydantic imports since we're using json_object response format
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import argparse
from pathlib import Path

logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")

# Setup logger
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("step1_pipeline_trace.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# No longer need Pydantic schema since we're using json_object response format

# Function to extract summary
def extract_summary(json_str):
    """
    Extract summary text from JSON string response.
    
    Args:
        json_str (str): JSON string containing the summary response
    
    Returns:
        str: Extracted summary text, or None if extraction fails
    """
    try:
        data = json.loads(json_str)
        return data.get("summary", None)
    except Exception as e:
        return None


def _safe_tag(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")

def summarize_product_summary_parallel(df, system_prompt, user_prompt, model: str, provider: str, max_threads=32):
    """
    Generate product-level summaries from theme summaries using parallel processing with LLM.
    
    Args:
        df (pandas.DataFrame): DataFrame containing theme summaries
        system_prompt (str): System prompt for the LLM summarization
        user_prompt (str): User prompt template for the LLM summarization
        max_threads (int): Maximum number of threads for parallel processing (default: 32)
    
    Returns:
        pandas.DataFrame: DataFrame with generated product summaries
    """
    
    # Worker function
    def process_group(group_data):
        product, data_type, theme_summary_pairs = group_data
        # Extract theme names and summaries
        theme_names = [pair[0] for pair in theme_summary_pairs]
        theme_summaries_list = [pair[1] for pair in theme_summary_pairs]
        theme_summary_text = "\n".join(theme_summaries_list)
        
        # Create theme summary with theme names for debugging/analysis
        theme_summary_with_theme_names = "\n".join([f"{theme}: {summary}" for theme, summary in zip(theme_names, theme_summaries_list)])
        
        max_retries = 2
        
        for attempt in range(max_retries):
            try:
                user_prompt_formatted = user_prompt.format(placeholder=theme_summary_with_theme_names)
                _, raw_output, token_usage_this_call = llm_model_call(system_prompt, user_prompt_formatted, model, provider)
                
                if raw_output is None:
                    raise Exception("LLM call returned None response")
                
                summary_text = extract_summary(raw_output)
                if summary_text is None:
                    raise Exception("Failed to extract summary from LLM response")
                
                print(f"✅ SUCCESS: Summary generated for {product} (attempt {attempt + 1})")
                break  # Success, exit retry loop
                
            except Exception as e:
                print(f"❌ ERROR for {product} (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    summary_text = None
                    token_usage_this_call = {
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "api_calls": 0,
                        "cached_tokens": 0
                    }
        
        return {
            "productcode": product,
            "data_type": data_type,
            "theme_summary": theme_summary_text,
            "theme_summary_with_theme_names": theme_summary_with_theme_names,
            "product_summary": summary_text,
            "token_usage_this_iteration": token_usage_this_call
        }
    
    # Prepare groups - include theme names for theme coverage evaluation
    groups = [
        (product, data_type, list(zip(group['theme'], group['theme_summary'])))
        for (product, data_type), group in df.groupby(['productcode', 'data_type'])
    ]
    
    results = []
    
    # Parallel processing
    num_threads = min(max_threads, len(groups))
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_group = {executor.submit(process_group, group): group for group in groups}
        for future in as_completed(future_to_group):
            results.append(future.result())
    
    return pd.DataFrame(results)

def _run_product_level_summary(
    product_theme_summary: pd.DataFrame,
    dataset_name: str,
    provider: str,
    model: str,
    output_dir: Path,
    count_themes_used_for_product_summary: int,
) -> None:
    model_name_safe = _safe_tag(model)

    select_top_theme_prod = product_theme_summary.groupby(['productcode', 'theme'], as_index=False).agg({'opinion_count': 'max'})
    select_top_theme_prod['prod_theme_rank'] = select_top_theme_prod.groupby('productcode')['opinion_count'].rank(
        method='first', ascending=False
    ).astype(int)

    select_top_theme_prod_summary = select_top_theme_prod[
        select_top_theme_prod['prod_theme_rank'] <= count_themes_used_for_product_summary
    ]

    product_theme_summary_subset = pd.merge(
        product_theme_summary,
        select_top_theme_prod_summary[['productcode', 'theme']],
        on=['productcode', 'theme'],
        how='inner'
    )

    product_theme_summary_subset.sort_values(by='opinion_count', ascending=False, inplace=True)

    theme_list_prod_level = product_theme_summary_subset.groupby("productcode", as_index=False).agg({"theme": list})

    with open(f'prompts/{dataset_name}/product_summary/{dataset_name}_product_summary_system_prompt_from_paper.txt', 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    with open(f'prompts/{dataset_name}/product_summary/{dataset_name}_product_summary_user_prompt.txt', 'r', encoding='utf-8') as f:
        user_prompt = f.read()

    max_threads = 32 if provider == "togetherai" else 64
    product_summary_df = summarize_product_summary_parallel(
        product_theme_summary_subset,
        system_prompt,
        user_prompt,
        model=model,
        provider=provider,
        max_threads=max_threads,
    )

    product_summary_df['summary_word_count'] = product_summary_df['product_summary'].apply(
        lambda x: len(x.split()) if pd.notna(x) and x is not None else 0
    )

    product_summary_df = pd.merge(product_summary_df, theme_list_prod_level, on='productcode', how='inner')

    output_dir.mkdir(parents=True, exist_ok=True)
    product_summary_df.to_csv(output_dir / 'product_summary.csv', index=False)
    product_summary_df.to_parquet(output_dir / f'product_summary_{model_name_safe}_{dataset_name}.parquet', index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Product-level summary generation (local runner, no Valohai).")
    ap.add_argument("--theme-summary-path", required=True, help="Path to product_theme_summary_*.parquet")
    ap.add_argument("--datasetname", choices=["peersum", "space"], required=True)
    ap.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--count-themes-used-for-product-summary", type=int, default=6)
    args = ap.parse_args()

    product_theme_summary = pd.read_parquet(args.theme_summary_path)
    print("Shape of input data", product_theme_summary.shape)

    _run_product_level_summary(
        product_theme_summary=product_theme_summary,
        dataset_name=args.datasetname,
        provider=args.provider,
        model=args.model,
        output_dir=Path(args.output_dir),
        count_themes_used_for_product_summary=args.count_themes_used_for_product_summary,
    )