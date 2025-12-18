import pandas as pd
import os
import random
import logging
import tiktoken
import valohai
import concurrent.futures
import json
from tqdm import tqdm
from utils import create_alias
from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()

input_data = pd.read_parquet(valohai.inputs("dataset_for_redundancy_testing").path())
# input_data = input_data.sample(n=500, random_state=42)
# input_data = input_data.reset_index(drop=True)
print(input_data.shape)

# Read prompts
with open('prompts/opinion_redundancy/opinion_red_theme_summary_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt = f.read()
with open('prompts/opinion_redundancy/opinion_red_theme_summary_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt = f.read()

# Function to extract summary (legacy - for backward compatibility)
def extract_summary(json_str):
    """
    Extract summary text from JSON string response.
    
    Args:
        json_str (str): JSON string containing the summary response
    
    Returns:
        str: Extracted summary text
            - None if json_str is None (422 error - will be filtered)
            - "" if json_str is "" (retry failures - tracked but kept)
            - Summary text if successful
            - None if JSON parsing fails
    """
    # Handle None (422 errors)
    if json_str is None:
        return None
    
    # Handle empty string (retry failures)
    if json_str == "":
        return ""
    
    try:
        data = json.loads(json_str)
        return data.get("summary", None)
    except Exception as e:
        return None

 # Define the tokenizer based on the OpenAI model you are using
def count_tokens(text, model_name):
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))

def llm_model_call(system_prompt, user_prompt, model, provider="openai", max_retries=4):
    """
    LLM model call with JSON object response format and retry logic.
    Supports both OpenAI and TogetherAI.
    
    Retries on transient errors (503, 429, 500, network errors) with exponential backoff.
    Does NOT retry on 422 errors (bad requests/invalid input).
    
    Args:
        system_prompt (str): System prompt for the model
        user_prompt (str): User prompt for the model
        model (str): Model name to use
        provider (str): Provider to use - "openai" or "togetherai"
        max_retries (int): Maximum number of retry attempts (default: 4)
        
    Returns:
        tuple: (response, raw_output, token_usage)
    """
    import time
    
    for attempt in range(max_retries):
        try:
            # Initialize client based on provider
            if provider == "togetherai":
                from together import Together
                client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
            else:  # default to openai
                from openai import OpenAI
                client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            
            # Use json_object response format instead of Pydantic schema
            response_format = {"type": "json_object"}
            response = client.chat.completions.create(
                model=model,
                response_format=response_format,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                logprobs=True,
                max_tokens=500
            )
            
            # Return raw output for parsing by calling code
            output = response.choices[0].message.content.strip()
            
            current_call_tokens = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "api_calls": 1,
                "cached_tokens": 0
            }
            
            try:
                if hasattr(response.usage, "prompt_tokens_details") and hasattr(response.usage.prompt_tokens_details, "cached_tokens"):
                    current_call_tokens["cached_tokens"] = response.usage.prompt_tokens_details.cached_tokens
            except AttributeError:
                pass
            
            # Success - return immediately
            return response, output, current_call_tokens
                
        except Exception as e:
            error_message = str(e)
            
            # Check if it's a 422 error (don't retry - bad request/invalid input)
            if "422" in error_message or "Unprocessable Entity" in error_message:
                logging.error(f"❌ 422 Error (no retry): {e}")
                # Return None to indicate 422 error - will be filtered out
                return None, None, {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "api_calls": 0,
                    "cached_tokens": 0
                }
            
            # For all other errors, retry with exponential backoff
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) + random.uniform(0, 1)  # 1s, 2s, 4s, 8s, 16s
                logging.warning(f"⚠️  Attempt {attempt + 1}/{max_retries} failed: {e}")
                logging.warning(f"   Retrying in {wait_time:.2f}s...")
                time.sleep(wait_time)
            else:
                # Final attempt failed - return empty string to track retry failures
                logging.error(f"❌ All {max_retries} attempts failed: {e}")
                return None, "", {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "api_calls": 0,
                    "cached_tokens": 0
                }

# Count tokens for opinions_text
input_data['opinions_text_no_redundancy_tokens'] = input_data['opinions_text_no_redundancy'].apply(lambda x: count_tokens(x, 'gpt-4'))
# Count tokens for final_text
input_data['opinions_text_with_redundancy_tokens'] = input_data['opinions_text_with_redundancy'].apply(lambda x: count_tokens(x, 'gpt-4'))


# -----------------------
# Helper: Process one row
# -----------------------
def process_single_row(row, system_prompt, user_prompt, config, shuffle=False):
    """
    Generate summaries for a single row.
    Args:
        row: a single row from sampled_df
        system_prompt: system prompt for LLM
        user_prompt: user prompt template with {placeholder}
        config: dictionary with model + provider info
        shuffle: whether to shuffle opinions_text_with_redundancy
    """
    model = config["theme_summary_model_redundancy_testing"]
    provider = config["theme_summary_provider_redundancy_testing"]

    result = {
        "summary_v1": None,
        "summary_v2": None,
        "shuffle_flag": shuffle,
        "opinions_text_with_redundancy_shuffled": None,
        "token_usage_v1": None,
        "token_usage_v2": None
    }

    try:
        # --- Summary V1 (no redundancy)
        if pd.notna(row.get("opinions_text_no_redundancy", None)):
            user_prompt_v1 = user_prompt.format(placeholder=row["opinions_text_no_redundancy"])
            _, raw_output_v1, token_usage_v1 = llm_model_call(system_prompt, user_prompt_v1, model, provider)
            result["summary_v1"] = extract_summary(raw_output_v1)
            result["token_usage_v1"] = token_usage_v1

        # --- Summary V2 (with redundancy)
        if pd.notna(row.get("opinions_text_with_redundancy", None)):
            opinions_text = row["opinions_text_with_redundancy"]
            
            if shuffle:
                # Split, shuffle, and join
                opinions_list = opinions_text.split('\n')
                random.shuffle(opinions_list)
                opinions_text = '\n'.join(opinions_list)

            # Store the final opinions_text (shuffled or not) that will be used for summary_v2
            result["opinions_text_with_redundancy_shuffled"] = opinions_text

            user_prompt_v2 = user_prompt.format(placeholder=opinions_text)
            _, raw_output_v2, token_usage_v2 = llm_model_call(system_prompt, user_prompt_v2, model, provider)
            result["summary_v2"] = extract_summary(raw_output_v2)
            result["token_usage_v2"] = token_usage_v2

    except Exception as e:
        logging.error(f"❌ Error for ProductCode={row['ProductCode']} | Theme={row['theme']}: {e}")

    return result


# -----------------------
# Main threaded function
# -----------------------
def generate_summaries_threaded(sampled_df, system_prompt, user_prompt, config, max_workers=5, shuffle=False):
    """
    Generate summaries for all rows in sampled_df using multithreading,
    preserving row order.
    """
    print(f"🚀 Generating summaries using {max_workers} threads — Model: {config['theme_summary_model_redundancy_testing']} ({config['theme_summary_provider_redundancy_testing']})")

    results = [None] * len(sampled_df)  # pre-allocate

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(process_single_row, row, system_prompt, user_prompt, config, shuffle): idx
            for idx, row in sampled_df.iterrows()
        }

        for future in tqdm(concurrent.futures.as_completed(future_to_index), total=len(future_to_index), desc="Generating Summaries"):
            idx = future_to_index[future]
            results[idx] = future.result()  # preserve alignment

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    # Assign new columns directly to sampled_df
    sampled_df = sampled_df.copy()
    sampled_df["summary_v1"] = results_df["summary_v1"]
    sampled_df["summary_v2"] = results_df["summary_v2"]
    sampled_df["shuffle_flag"] = results_df["shuffle_flag"]
    sampled_df["opinions_text_with_redundancy_shuffled"] = results_df["opinions_text_with_redundancy_shuffled"]
    sampled_df["model_name"] = config["theme_summary_model_redundancy_testing"]

    # Aggregate token usage for v1 (no redundancy) and v2 (with redundancy)
    total_input_tokens_v1 = 0
    total_output_tokens_v1 = 0
    total_total_tokens_v1 = 0
    total_api_calls_v1 = 0
    total_cached_tokens_v1 = 0
    
    total_input_tokens_v2 = 0
    total_output_tokens_v2 = 0
    total_total_tokens_v2 = 0
    total_api_calls_v2 = 0
    total_cached_tokens_v2 = 0
    
    for token_usage_v1 in results_df['token_usage_v1']:
        if isinstance(token_usage_v1, dict):
            total_input_tokens_v1 += token_usage_v1.get('input_tokens', 0)
            total_output_tokens_v1 += token_usage_v1.get('output_tokens', 0)
            total_total_tokens_v1 += token_usage_v1.get('total_tokens', 0)
            total_api_calls_v1 += token_usage_v1.get('api_calls', 0)
            total_cached_tokens_v1 += token_usage_v1.get('cached_tokens', 0)
    
    for token_usage_v2 in results_df['token_usage_v2']:
        if isinstance(token_usage_v2, dict):
            total_input_tokens_v2 += token_usage_v2.get('input_tokens', 0)
            total_output_tokens_v2 += token_usage_v2.get('output_tokens', 0)
            total_total_tokens_v2 += token_usage_v2.get('total_tokens', 0)
            total_api_calls_v2 += token_usage_v2.get('api_calls', 0)
            total_cached_tokens_v2 += token_usage_v2.get('cached_tokens', 0)
    
    # Create token usage dataframe with 2 rows
    token_usage_summary_generation = pd.DataFrame([
        {
            'stage': 'summary_generation_without_redundancy',
            'model_name': config["theme_summary_model_redundancy_testing"],
            'total_input_tokens': total_input_tokens_v1,
            'total_output_tokens': total_output_tokens_v1,
            'total_total_tokens': total_total_tokens_v1,
            'total_api_calls': total_api_calls_v1,
            'total_cached_tokens': total_cached_tokens_v1
        },
        {
            'stage': 'summary_generation_with_redundancy',
            'model_name': config["theme_summary_model_redundancy_testing"],
            'total_input_tokens': total_input_tokens_v2,
            'total_output_tokens': total_output_tokens_v2,
            'total_total_tokens': total_total_tokens_v2,
            'total_api_calls': total_api_calls_v2,
            'total_cached_tokens': total_cached_tokens_v2
        }
    ])

    return sampled_df, token_usage_summary_generation

sampled_df_with_summaries, token_usage_summary_generation = generate_summaries_threaded(
    input_data,
    system_prompt,
    user_prompt,
    config,
    max_workers = 16 if config["theme_summary_provider_redundancy_testing"] == "togetherai" else 128,
    shuffle=config["opinion_shuffle_bool"]
)

dataset_path_csv = valohai.outputs().path('theme_summary_redundancy_testing.csv')
sampled_df_with_summaries.to_csv(dataset_path_csv, index=False)

dataset_path_parquet = valohai.outputs().path('theme_summary_redundancy_testing.parquet')
sampled_df_with_summaries.to_parquet(dataset_path_parquet, index=False)
create_alias(dataset_path_parquet, 'theme_summary_redundancy_testing_current')

########################################################
# validation starts here
# 1. theme coverage validation

# Track failure types before filtering
total_rows_before_filter = len(sampled_df_with_summaries)
rows_with_422_errors_v1 = sampled_df_with_summaries['summary_v1'].isna().sum()
rows_with_422_errors_v2 = sampled_df_with_summaries['summary_v2'].isna().sum()
rows_with_retry_failures_v1 = (sampled_df_with_summaries['summary_v1'] == "").sum()
rows_with_retry_failures_v2 = (sampled_df_with_summaries['summary_v2'] == "").sum()

print(f"\n{'='*60}")
print(f"📊 SUMMARY GENERATION FAILURE ANALYSIS")
print(f"{'='*60}")
print(f"Total rows processed: {total_rows_before_filter}")
print(f"\nSummary V1 (no redundancy):")
print(f"  - 422 errors (bad input): {rows_with_422_errors_v1}")
print(f"  - Retry failures (server issues): {rows_with_retry_failures_v1}")
print(f"  - Successful: {total_rows_before_filter - rows_with_422_errors_v1 - rows_with_retry_failures_v1}")
print(f"\nSummary V2 (with redundancy):")
print(f"  - 422 errors (bad input): {rows_with_422_errors_v2}")
print(f"  - Retry failures (server issues): {rows_with_retry_failures_v2}")
print(f"  - Successful: {total_rows_before_filter - rows_with_422_errors_v2 - rows_with_retry_failures_v2}")
print(f"{'='*60}\n")

# Save retry failures for analysis (if any)
if rows_with_retry_failures_v2 > 0:
    retry_failed_df = sampled_df_with_summaries[sampled_df_with_summaries['summary_v2'] == ""]
    retry_failed_path = valohai.outputs().path('summary_generation_retry_failures.csv')
    retry_failed_df.to_csv(retry_failed_path, index=False)
    print(f"💾 Saved {rows_with_retry_failures_v2} retry-failed rows to: summary_generation_retry_failures.csv\n")

# considering only the rows with non null and non-empty summary_v2
# Exclude both None (422 errors) and "" (retry failures)
sampled_df_with_summaries = sampled_df_with_summaries[
    pd.notnull(sampled_df_with_summaries['summary_v2']) & 
    (sampled_df_with_summaries['summary_v2'] != "")
]
print(f"After filtering (removed 422 errors AND retry failures): {sampled_df_with_summaries.shape[0]} rows")
print(f"  - Excluded {rows_with_422_errors_v2} rows with 422 errors")
print(f"  - Excluded {rows_with_retry_failures_v2} rows with retry failures\n")

# Read prompts
with open('prompts/opinion_redundancy/opinion_red_theme_summary_coverage_check_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt_ts_coverage = f.read()
with open('prompts/opinion_redundancy/opinion_red_theme_summary_coverage_check_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt_ts_coverage = f.read()

def extract_answer_reasoning(json_str):
    """Extract 'answer' and 'reasoning' from JSON string returned by LLM."""
    try:
        data = json.loads(json_str)
        answer = data.get("answer")
        reasoning = data.get("reasoning")
        return answer, reasoning
    except json.JSONDecodeError as e:
        logging.error(f"❌ Failed to parse JSON: {e}")
        return None, None
    
def process_row_ts_coverage(row, system_prompt_template, user_prompt_template, config):
    """
    Process a single row to compare coverage of two summaries using LLM.
    """
    result = {
        "ProductCode": row["ProductCode"],
        "theme": row["theme"],
        "dataset_number": row["dataset_number"],
        "llm_output": None,
        "answer": None,
        "reasoning": None,
        "token_usage": None
    }
    
    try:
        # Format the user prompt with the opinions text and summaries
        user_prompt = user_prompt_template.format(
            input=row["opinions_text_no_redundancy"],
            summary_v1=row["summary_v1"],
            summary_v2=row["summary_v2"]
        )
        
        _, raw_output, token_usage = llm_model_call(
            system_prompt_template,
            user_prompt,
            config["theme_evaluation_model_redundancy_testing"],
            config["theme_evaluation_provider_redundancy_testing"]
        )
        
        result["llm_output"] = raw_output
        result["token_usage"] = token_usage
        # Extract answer and reasoning from the LLM JSON output
        answer, reasoning = extract_answer_reasoning(raw_output)
        result["answer"] = answer
        result["reasoning"] = reasoning
        
    except Exception as e:
        logging.error(f"❌ Error for ProductCode={row['ProductCode']} | Theme={row['theme']}: {e}")
    
    return result

def llm_coverage_at_scale_multithreaded(df, system_prompt_template, user_prompt_template, config, max_workers=5):
    """
    Run LLM coverage evaluation at scale with multithreading.
    
    Args:
        df (pd.DataFrame): DataFrame with columns ['ProductCode','theme','sentiment','opinions_text_no_redundancy','summary_v1','summary_v2']
        system_prompt_template (str): System prompt for LLM
        user_prompt_template (str): User prompt template with placeholders {input}, {summary_v1}, {summary_v2}
        config (dict): Configuration with model name and provider
        max_workers (int): Number of threads
    
    Returns:
        tuple: (df_final, aggregated_token_usage_dict)
            - df_final: Original DataFrame with extra columns ['coverage_decision','llm_output','token_usage']
            - aggregated_token_usage_dict: Dictionary with aggregated token usage
    """
    
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = {executor.submit(process_row_ts_coverage, row, system_prompt_template, user_prompt_template, config): idx 
                   for idx, row in df.iterrows()}
        
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            res = future.result()
            results.append(res)
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(results)
    
    # Aggregate token usage
    total_input_tokens = 0
    total_output_tokens = 0
    total_total_tokens = 0
    total_api_calls = 0
    total_cached_tokens = 0
    
    for token_usage in results_df['token_usage']:
        if isinstance(token_usage, dict):
            total_input_tokens += token_usage.get('input_tokens', 0)
            total_output_tokens += token_usage.get('output_tokens', 0)
            total_total_tokens += token_usage.get('total_tokens', 0)
            total_api_calls += token_usage.get('api_calls', 0)
            total_cached_tokens += token_usage.get('cached_tokens', 0)
    
    aggregated_token_usage = {
        'total_input_tokens': total_input_tokens,
        'total_output_tokens': total_output_tokens,
        'total_total_tokens': total_total_tokens,
        'total_api_calls': total_api_calls,
        'total_cached_tokens': total_cached_tokens
    }
    
    # Merge back to original df
    df_final = df.merge(results_df, on=["ProductCode", "theme", "dataset_number"], how="left")
    return df_final, aggregated_token_usage

# Run coverage validation 3 times to measure LLM consistency
coverage_iterations = []
coverage_token_usage_list = []
coverage_individual_runs = []

for iteration in range(1, 4):  # Iterations 1, 2, 3
    print(f"\n🔄 Running Coverage Validation - Iteration {iteration}/3...")
    
    sampled_df_with_coverage_iter, token_usage_coverage_iter = llm_coverage_at_scale_multithreaded(
    sampled_df_with_summaries,
    system_prompt_ts_coverage,
    user_prompt_ts_coverage,
    config,
    max_workers = 16 if config["theme_evaluation_provider_redundancy_testing"] == "togetherai" else 128
)

# Rename columns to distinguish from other metrics
    sampled_df_with_coverage_iter = sampled_df_with_coverage_iter.rename(columns={
    'answer': 'coverage_answer',
    'reasoning': 'coverage_reasoning',
    'llm_output': 'coverage_llm_output'
})

    # Add iteration_number column
    sampled_df_with_coverage_iter['iteration_number'] = iteration
    
    # Store for combining later
    coverage_iterations.append(sampled_df_with_coverage_iter)
    coverage_token_usage_list.append(token_usage_coverage_iter)

# Group by dataset_number and get coverage answer counts
    summarised_coverage_iter = sampled_df_with_coverage_iter.groupby('dataset_number')['coverage_answer'] \
    .value_counts().unstack(fill_value=0)

    # Ensure all answer columns exist (fill with 0 if missing)
    for col in ["1", "2", "3"]:  # These are strings from LLM JSON output
        if col not in summarised_coverage_iter.columns:
            summarised_coverage_iter[col] = 0

# Rename columns to 'answer_1', 'answer_2', 'answer_3'
    summarised_coverage_iter = summarised_coverage_iter.rename(columns=lambda x: f"answer_{x}").reset_index()
    
    # Add metadata columns
    summarised_coverage_iter['shuffle'] = config["opinion_shuffle_bool"]
    summarised_coverage_iter['model_name'] = config["theme_evaluation_model_redundancy_testing"]
    summarised_coverage_iter['metric'] = 'coverage'
    summarised_coverage_iter['iteration_number'] = iteration
    
    # Log anomalous answer values (not 1, 2, or 3)
    anomalous_answers = sampled_df_with_coverage_iter[
        ~sampled_df_with_coverage_iter['coverage_answer'].isin(["1", "2", "3"])
    ]
    if len(anomalous_answers) > 0:
        logging.warning(f"⚠️  Iteration {iteration}: Found {len(anomalous_answers)} anomalous answer values (not 1, 2, or 3)")
        print(f"⚠️  Iteration {iteration}: {len(anomalous_answers)} rows with anomalous answers")
    
    # Store for individual run CSV
    coverage_individual_runs.append(summarised_coverage_iter)
    
    # Save individual run CSV
    coverage_run_path = valohai.outputs().path(f'coverage_validation_run_{iteration}.csv')
    summarised_coverage_iter.to_csv(coverage_run_path, index=False)
    
    print(f"✅ Coverage Validation Iteration {iteration} complete ({len(sampled_df_with_coverage_iter)} rows processed)")
    print(f"💾 Saved coverage_validation_run_{iteration}.csv")

# Combine all 3 iterations into one DataFrame
print(f"\n📊 Combining all 3 coverage iterations...")
sampled_df_with_coverage_all_runs = pd.concat(coverage_iterations, ignore_index=True)
coverage_all_runs_path = valohai.outputs().path('sampled_df_with_coverage_all_runs.parquet')
sampled_df_with_coverage_all_runs.to_parquet(coverage_all_runs_path, index=False)
print(f"💾 Saved sampled_df_with_coverage_all_runs.parquet ({len(sampled_df_with_coverage_all_runs)} total rows)")

# Aggregate across 3 iterations by dataset_number
print(f"📊 Aggregating coverage results across 3 iterations...")
coverage_aggregated_list = []

for df_run in coverage_individual_runs:
    # Select only needed columns for aggregation (columns already guaranteed to exist)
    df_agg = df_run[['dataset_number', 'answer_1', 'answer_2', 'answer_3']].copy()
    coverage_aggregated_list.append(df_agg)

# Combine all runs
coverage_combined = pd.concat(coverage_aggregated_list, ignore_index=True)

# Calculate mean and std by dataset_number
coverage_aggregated = coverage_combined.groupby('dataset_number').agg({
    'answer_1': ['mean', 'std'],
    'answer_2': ['mean', 'std'],
    'answer_3': ['mean', 'std']
}).reset_index()

# Flatten column names
coverage_aggregated.columns = ['dataset_number', 'answer_1_mean', 'answer_1_std', 
                                 'answer_2_mean', 'answer_2_std', 
                                 'answer_3_mean', 'answer_3_std']

# Round mean and std columns to 3 decimals
coverage_aggregated[['answer_1_mean', 'answer_1_std', 'answer_2_mean', 'answer_2_std', 'answer_3_mean', 'answer_3_std']] = \
    coverage_aggregated[['answer_1_mean', 'answer_1_std', 'answer_2_mean', 'answer_2_std', 'answer_3_mean', 'answer_3_std']].round(3)

# Add metadata
coverage_aggregated['shuffle'] = config["opinion_shuffle_bool"]
coverage_aggregated['generation_model'] = config["theme_summary_model_redundancy_testing"]
coverage_aggregated['evaluation_model'] = config["theme_evaluation_model_redundancy_testing"]
coverage_aggregated['metric'] = 'coverage'

# Save aggregated results
coverage_aggregated_path = valohai.outputs().path('summarised_coverage_results_aggregated.csv')
coverage_aggregated.to_csv(coverage_aggregated_path, index=False)
print(f"✅ Saved summarised_coverage_results_aggregated.csv\n")

# 2. theme faithfulness validation
# Read prompts
with open('prompts/opinion_redundancy/opinion_red_theme_summary_faithfullness_check_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt_ts_faithfulness = f.read()
with open('prompts/opinion_redundancy/opinion_red_theme_summary_faithfullness_check_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt_ts_faithfulness = f.read()

# Run faithfulness validation 3 times to measure LLM consistency
faithfulness_iterations = []
faithfulness_token_usage_list = []
faithfulness_individual_runs = []

for iteration in range(1, 4):  # Iterations 1, 2, 3
    print(f"\n🔄 Running Faithfulness Validation - Iteration {iteration}/3...")
    
    sampled_df_with_faithfulness_iter, token_usage_faithfulness_iter = llm_coverage_at_scale_multithreaded(
    sampled_df_with_summaries,
    system_prompt_ts_faithfulness,
    user_prompt_ts_faithfulness,
    config,
    max_workers = 16 if config["theme_evaluation_provider_redundancy_testing"] == "togetherai" else 128
)

# Rename columns to distinguish from coverage
    sampled_df_with_faithfulness_iter = sampled_df_with_faithfulness_iter.rename(columns={
    'answer': 'faithfulness_answer',
    'reasoning': 'faithfulness_reasoning',
    'llm_output': 'faithfulness_llm_output'
})

    # Add iteration_number column
    sampled_df_with_faithfulness_iter['iteration_number'] = iteration
    
    # Store for combining later
    faithfulness_iterations.append(sampled_df_with_faithfulness_iter)
    faithfulness_token_usage_list.append(token_usage_faithfulness_iter)

# Group by dataset_number and get faithfulness answer counts
    summarised_faithfulness_iter = sampled_df_with_faithfulness_iter.groupby('dataset_number')['faithfulness_answer'] \
    .value_counts().unstack(fill_value=0)

    # Ensure all answer columns exist (fill with 0 if missing)
    for col in ["1", "2", "3"]:  # These are strings from LLM JSON output
        if col not in summarised_faithfulness_iter.columns:
            summarised_faithfulness_iter[col] = 0

# Rename columns to 'answer_1', 'answer_2', 'answer_3'
    summarised_faithfulness_iter = summarised_faithfulness_iter.rename(columns=lambda x: f"answer_{x}").reset_index()
    
    # Add metadata columns
    summarised_faithfulness_iter['shuffle'] = config["opinion_shuffle_bool"]
    summarised_faithfulness_iter['model_name'] = config["theme_evaluation_model_redundancy_testing"]
    summarised_faithfulness_iter['metric'] = 'faithfulness'
    summarised_faithfulness_iter['iteration_number'] = iteration
    
    # Log anomalous answer values (not 1, 2, or 3)
    anomalous_answers = sampled_df_with_faithfulness_iter[
        ~sampled_df_with_faithfulness_iter['faithfulness_answer'].isin(["1", "2", "3"])
    ]
    if len(anomalous_answers) > 0:
        logging.warning(f"⚠️  Iteration {iteration}: Found {len(anomalous_answers)} anomalous answer values (not 1, 2, or 3)")
        print(f"⚠️  Iteration {iteration}: {len(anomalous_answers)} rows with anomalous answers")
    
    # Store for individual run CSV
    faithfulness_individual_runs.append(summarised_faithfulness_iter)
    
    # Save individual run CSV
    faithfulness_run_path = valohai.outputs().path(f'faithfulness_validation_run_{iteration}.csv')
    summarised_faithfulness_iter.to_csv(faithfulness_run_path, index=False)
    
    print(f"✅ Faithfulness Validation Iteration {iteration} complete ({len(sampled_df_with_faithfulness_iter)} rows processed)")
    print(f"💾 Saved faithfulness_validation_run_{iteration}.csv")

# Combine all 3 iterations into one DataFrame
print(f"\n📊 Combining all 3 faithfulness iterations...")
sampled_df_with_faithfulness_all_runs = pd.concat(faithfulness_iterations, ignore_index=True)
faithfulness_all_runs_path = valohai.outputs().path('sampled_df_with_faithfulness_all_runs.parquet')
sampled_df_with_faithfulness_all_runs.to_parquet(faithfulness_all_runs_path, index=False)
print(f"💾 Saved sampled_df_with_faithfulness_all_runs.parquet ({len(sampled_df_with_faithfulness_all_runs)} total rows)")

# Aggregate across 3 iterations by dataset_number
print(f"📊 Aggregating faithfulness results across 3 iterations...")
faithfulness_aggregated_list = []

for df_run in faithfulness_individual_runs:
    # Select only needed columns for aggregation (columns already guaranteed to exist)
    df_agg = df_run[['dataset_number', 'answer_1', 'answer_2', 'answer_3']].copy()
    faithfulness_aggregated_list.append(df_agg)

# Combine all runs
faithfulness_combined = pd.concat(faithfulness_aggregated_list, ignore_index=True)

# Calculate mean and std by dataset_number
faithfulness_aggregated = faithfulness_combined.groupby('dataset_number').agg({
    'answer_1': ['mean', 'std'],
    'answer_2': ['mean', 'std'],
    'answer_3': ['mean', 'std']
}).reset_index()

# Flatten column names
faithfulness_aggregated.columns = ['dataset_number', 'answer_1_mean', 'answer_1_std', 
                                     'answer_2_mean', 'answer_2_std', 
                                     'answer_3_mean', 'answer_3_std']

# Round mean and std columns to 3 decimals
faithfulness_aggregated[['answer_1_mean', 'answer_1_std', 'answer_2_mean', 'answer_2_std', 'answer_3_mean', 'answer_3_std']] = \
    faithfulness_aggregated[['answer_1_mean', 'answer_1_std', 'answer_2_mean', 'answer_2_std', 'answer_3_mean', 'answer_3_std']].round(3)

# Add metadata
faithfulness_aggregated['shuffle'] = config["opinion_shuffle_bool"]
faithfulness_aggregated['generation_model'] = config["theme_summary_model_redundancy_testing"]
faithfulness_aggregated['evaluation_model'] = config["theme_evaluation_model_redundancy_testing"]
faithfulness_aggregated['metric'] = 'faithfulness'

# Save aggregated results
faithfulness_aggregated_path = valohai.outputs().path('summarised_faithfulness_results_aggregated.csv')
faithfulness_aggregated.to_csv(faithfulness_aggregated_path, index=False)
print(f"✅ Saved summarised_faithfulness_results_aggregated.csv\n")

# Combine all token usage into a single DataFrame
# 2 rows from summary generation + 3 coverage + 3 faithfulness = 8 rows total
token_usage_rows = []

# Add coverage token usage (3 iterations)
for i, token_usage_coverage in enumerate(coverage_token_usage_list, 1):
    token_usage_rows.append({
        'stage': 'coverage',
        'model_name': config["theme_evaluation_model_redundancy_testing"],
        'total_input_tokens': token_usage_coverage['total_input_tokens'],
        'total_output_tokens': token_usage_coverage['total_output_tokens'],
        'total_total_tokens': token_usage_coverage['total_total_tokens'],
        'total_api_calls': token_usage_coverage['total_api_calls'],
        'total_cached_tokens': token_usage_coverage['total_cached_tokens'],
        'iteration_number': i
    })

# Add faithfulness token usage (3 iterations)
for i, token_usage_faithfulness in enumerate(faithfulness_token_usage_list, 1):
    token_usage_rows.append({
        'stage': 'faithfulness',
        'model_name': config["theme_evaluation_model_redundancy_testing"],
        'total_input_tokens': token_usage_faithfulness['total_input_tokens'],
        'total_output_tokens': token_usage_faithfulness['total_output_tokens'],
        'total_total_tokens': token_usage_faithfulness['total_total_tokens'],
        'total_api_calls': token_usage_faithfulness['total_api_calls'],
        'total_cached_tokens': token_usage_faithfulness['total_cached_tokens'],
        'iteration_number': i
    })

# Combine: 2 from summary generation + 6 from validation (3 coverage + 3 faithfulness)
token_usage_combined_df = pd.concat([
    token_usage_summary_generation,
    pd.DataFrame(token_usage_rows)
], ignore_index=True)

# Save combined token usage
token_usage_path_csv = valohai.outputs().path('token_usage_redundancy_testing.csv')
token_usage_combined_df.to_csv(token_usage_path_csv, index=False)
logging.info(f"Saved combined token usage data: {token_usage_combined_df.shape}")
print(f"\n💾 Saved token_usage_redundancy_testing.csv (8 rows: 2 summary + 3 coverage + 3 faithfulness)")