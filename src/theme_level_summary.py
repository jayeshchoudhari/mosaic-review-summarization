import valohai
import pandas as pd
import os
import time
import numpy as np

#taking care of warnings
import warnings
warnings.filterwarnings("ignore")

from utils import create_alias
from utils.auth import init_secrets
import logging
import json
from utils.project_utils import llm_model_call
# Removed Pydantic imports since we're using json_object response format
from concurrent.futures import ThreadPoolExecutor, as_completed
import nltk
nltk.download("punkt")
nltk.download('punkt_tab')
from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()
# Initialize secrets
init_secrets()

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

def summarize_opinions_parallel(df, system_prompt, user_prompt, max_threads=64):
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
                _, raw_output, token_usage_this_call = llm_model_call(system_prompt, user_prompt_formatted, config["theme_summary_model"], config["theme_summary_provider"])
                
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

# Read appropriate input based on config flag
if config['skip_opinion_clustering_flag'] == 1:
    # Read non-clustered output
    review_themes_data = pd.read_parquet(valohai.inputs("opinion_clustering_no_cluster").path())
    review_themes_data = review_themes_data[review_themes_data['data_type'] == 'test']
    print("📖 Reading non-clustered opinion data")
else:
    # Read clustered output
    review_themes_data = pd.read_parquet(valohai.inputs("opinion_clustering_with_cluster").path())
    review_themes_data = review_themes_data[review_themes_data['data_type'] == 'test']
    print("📖 Reading clustered opinion data")

# review_themes_data = review_themes_data.sample(n=20, random_state=42)
print("Shape of input data", review_themes_data.shape)
review_themes_data = review_themes_data[review_themes_data['sentiment'].isin(['positive', 'negative'])]
print("Shape of input data after filtering for positive and negative sentiments", review_themes_data.shape)

dataset_name = valohai.parameters("datasetname").value
model_name = valohai.parameters("modelname").value

if dataset_name == 'space':
# filtering for only those 6 themes that are present in SPACE dataset
    if config['top_6_theme_as_per_space_dataset']:
        SPACE_6_THEMES = ['Cleanliness', 'Rooms', 'Location', 'Staff & Service', 'Food', 'Building & Facilities']
        
        # Filter to 6 themes
        review_themes_data_final = review_themes_data[review_themes_data['theme'].isin(SPACE_6_THEMES)]
        print("Shape of input data after filtering for 6 themes", review_themes_data_final.shape)
        
        print(f"\n{'='*60}")
        print(f"📊 SPACE 6-THEME MODE (No Opinion Count Filtering)")
        print(f"{'='*60}")
        
    else:
        print(f"\n{'='*60}")
        print(f"📊 DYNAMIC THEME SELECTION (Top-N per Product)")
        print(f"{'='*60}")
        print(f"   Initial data shape: {review_themes_data.shape}")

        # Calculate opinion count per product x theme
        opinion_count_per_theme = review_themes_data.groupby(
            ['productcode', 'data_type', 'theme'], as_index=False
        ).size().rename(columns={'size': 'opinion_count'})

        print(f"   Total product x theme combinations: {len(opinion_count_per_theme)}")

        # Select top N themes per product based on opinion_count (no minimum threshold)
        top_n = config['count_themes_used_for_product_summary']

        # Rank themes within each product (descending by opinion_count)
        opinion_count_per_theme['rank'] = opinion_count_per_theme.groupby('productcode')['opinion_count'].rank(
            ascending=False, 
            method='first'  # First occurrence wins in case of tie
        )

        # Select only top N themes per product
        top_n_themes = opinion_count_per_theme[opinion_count_per_theme['rank'] <= top_n]

        print(f"\n{'='*60}")
        print(f"📊 Top {top_n} Themes per Product Selection")
        print(f"{'='*60}")
        print(f"   Themes before top-N selection: {len(opinion_count_per_theme)}")
        print(f"   Themes after top-N selection: {len(top_n_themes)}")
        print(f"   Themes excluded by top-N filter: {len(opinion_count_per_theme) - len(top_n_themes)}")

        # Check how many products have fewer than N themes
        products_with_fewer_themes = top_n_themes.groupby('productcode').size()
        products_below_n = (products_with_fewer_themes < top_n).sum()

        print(f"\n   Products with fewer than {top_n} themes: {products_below_n}")
        if products_below_n > 0:
            print(f"   ⚠️  {products_below_n} products have fewer than {top_n} themes")
        print(f"{'='*60}\n")

        # Merge to keep only top N themes
        review_themes_data_final = review_themes_data.merge(
            top_n_themes[['productcode', 'data_type', 'theme']],
            on=['productcode', 'data_type', 'theme'],
            how='inner'
        )
        
        print(f"📊 Final data shape: {review_themes_data_final.shape}")
        print(f"📊 Unique products: {review_themes_data_final['productcode'].nunique()}")
        print(f"📊 Unique themes: {review_themes_data_final['theme'].nunique()}")
        print(f"📊 Product x theme combinations: {review_themes_data_final.groupby(['productcode', 'theme']).ngroups}\n")
else:
    print(f"📊 PEERSUM DATA PROCESSING")
    print(f"   Initial data shape: {review_themes_data.shape}")
    
    # Filter to 5 main PeerSUM themes (exclude "Other")
    PEERSUM_5_THEMES = ['Advancement', 'Novelty', 'Clarity', 'Compliance', 'Soundness']
    review_themes_data_final = review_themes_data[
        review_themes_data['theme'].isin(PEERSUM_5_THEMES)
    ]
    print(f"   After filtering to 5 themes: {review_themes_data_final.shape}")
    print(f"   Unique papers: {review_themes_data_final['productcode'].nunique()}")
    print(f"   Unique themes: {review_themes_data_final['theme'].nunique()}")
    print(f"   Unique paper x theme combinations: {review_themes_data_final.groupby(['productcode', 'theme']).ngroups}")

print(f"{'='*60}")
print(f"📊 FINAL DATA FOR THEME SUMMARY GENERATION")
print(f"{'='*60}")
print(f"   Rows: {review_themes_data_final.shape[0]}")
print(f"   Unique products: {review_themes_data_final['productcode'].nunique()}")
print(f"   Unique themes (total): {review_themes_data_final['theme'].nunique()}")
print(f"   Unique product x theme combinations: {review_themes_data_final.groupby(['productcode', 'theme']).ngroups}")
print(f"{'='*60}\n")

if dataset_name == 'peersum_annotated':
    with open('prompts/peersum/theme_summary/peersum_theme_summary_system_prompt_from_paper.txt', 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    with open('prompts/peersum/theme_summary/peersum_theme_summary_user_prompt.txt', 'r', encoding='utf-8') as f:
        user_prompt = f.read()
else:
    with open(f'prompts/{dataset_name}/theme_summary/{dataset_name}_theme_summary_system_prompt_from_paper.txt', 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    with open(f'prompts/{dataset_name}/theme_summary/{dataset_name}_theme_summary_user_prompt.txt', 'r', encoding='utf-8') as f:
        user_prompt = f.read()

# Set max_threads based on provider to handle TogetherAI server overload
max_threads = 32 if config["theme_summary_provider"] == "togetherai" else 64
theme_summary_df, skipped_themes_df = summarize_opinions_parallel(review_themes_data_final, system_prompt, user_prompt, max_threads=max_threads)

# Add word count column for theme_summary
theme_summary_df['summary_word_count'] = theme_summary_df['theme_summary'].apply(
    lambda x: len(x.split()) if pd.notna(x) and x is not None else 0
)

logging.info(f"Shape of theme summary dataframe: {theme_summary_df.shape}")
print("null check", theme_summary_df.isnull().sum())

# Extract token usage data and save as CSV (single row with aggregated totals)
if 'token_usage_this_iteration' in theme_summary_df.columns:
    total_input_tokens = 0
    total_output_tokens = 0
    total_total_tokens = 0
    total_api_calls = 0
    total_cached_tokens = 0
    
    for idx, row in theme_summary_df.iterrows():
        token_usage = row['token_usage_this_iteration']
        if isinstance(token_usage, dict):
            total_input_tokens += token_usage.get('input_tokens', 0)
            total_output_tokens += token_usage.get('output_tokens', 0)
            total_total_tokens += token_usage.get('total_tokens', 0)
            total_api_calls += token_usage.get('api_calls', 0)
            total_cached_tokens += token_usage.get('cached_tokens', 0)
    
    # Create single row DataFrame with aggregated totals
    token_usage_df = pd.DataFrame([{
        'total_input_tokens': total_input_tokens,
        'total_output_tokens': total_output_tokens,
        'total_total_tokens': total_total_tokens,
        'total_api_calls': total_api_calls,
        'total_cached_tokens': total_cached_tokens
    }])
    
    token_usage_path_csv = valohai.outputs().path('token_usage_theme_level_summary.csv')
    token_usage_df.to_csv(token_usage_path_csv, index=False)
    create_alias(token_usage_path_csv, 'token_usage_theme_level_summary_current')
    logging.info(f"Saved token usage data: {token_usage_df.shape}")

# saving to valohai
theme_summary_df_save_path_parquet = valohai.outputs().path(f'product_theme_summary_{model_name}_{dataset_name}.parquet')
theme_summary_df.to_parquet(theme_summary_df_save_path_parquet, index=False)
create_alias(theme_summary_df_save_path_parquet, f'product_theme_summary_{model_name}_{dataset_name}_current')