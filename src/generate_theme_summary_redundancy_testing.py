import pandas as pd
import os
import random
import logging
import tiktoken
import valohai
import concurrent.futures
import json
import concurrent.futures
from tqdm import tqdm
from utils import create_alias
from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()

input_data = pd.read_parquet(valohai.inputs("dataset_for_redundancy_testing").path())
print(input_data.shape)

# Read prompts
with open('prompts/theme_summary_redundancy_testing_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt = f.read()
with open('prompts/theme_summary_redundancy_testing_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt = f.read()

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

 # Define the tokenizer based on the OpenAI model you are using
def count_tokens(text, model_name):
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))

def llm_model_call(system_prompt, user_prompt, model, provider="openai"):
    """
    LLM model call with JSON object response format. Supports both OpenAI and TogetherAI.
    
    Args:
        system_prompt (str): System prompt for the model
        user_prompt (str): User prompt for the model
        model (str): Model name to use
        provider (str): Provider to use - "openai" or "togetherai"
        
    Returns:
        tuple: (response, raw_output, token_usage)
    """
    try:
        # Initialize client based on provider
        if provider == "togetherai":
            from together import Together
            client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
#             print(f"Using TogetherAI client with model: {model}")
        else:  # default to openai
            from openai import OpenAI
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
#             print(f"Using OpenAI client with model: {model}")
        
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
            
        return response, output, current_call_tokens
            
    except Exception as e:
        logging.error(f"LLM API call failed: {e}")
        raise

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
        "opinions_text_with_redundancy_shuffled": None
    }

    try:
        # --- Summary V1 (no redundancy)
        if pd.notna(row.get("opinions_text_no_redundancy", None)):
            user_prompt_v1 = user_prompt.format(placeholder=row["opinions_text_no_redundancy"])
            _, raw_output_v1, _ = llm_model_call(system_prompt, user_prompt_v1, model, provider)
            result["summary_v1"] = extract_summary(raw_output_v1)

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
            _, raw_output_v2, _ = llm_model_call(system_prompt, user_prompt_v2, model, provider)
            result["summary_v2"] = extract_summary(raw_output_v2)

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
    print(f"🚀 Generating summaries using {max_workers} threads — Model: {config['theme_summary_model']} ({config['theme_summary_provider']})")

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
    sampled_df["model_name"] = config["theme_summary_model"]

    return sampled_df

sampled_df_with_summaries = generate_summaries_threaded(
    input_data,
    system_prompt,
    user_prompt,
    config,
    max_workers = 8 if config["theme_summary_provider"] == "togetherai" else 128,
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

# considering only the rows with non null summary_v2
sampled_df_with_summaries = sampled_df_with_summaries[pd.notnull(sampled_df_with_summaries['summary_v2'])]
print(sampled_df_with_summaries.shape)

# Read prompts
with open('prompts/theme_summary_coverage_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt_ts_coverage = f.read()
with open('prompts/theme_summary_coverage_user_prompt.txt', 'r', encoding='utf-8') as f:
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
        "reasoning": None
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
            config["theme_summary_model"],
            config["theme_summary_provider"]
        )
        
        result["llm_output"] = raw_output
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
        pd.DataFrame: Original DataFrame with extra columns ['coverage_decision','llm_output','token_usage']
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
    
    # Merge back to original df
    df_final = df.merge(results_df, on=["ProductCode", "theme", "dataset_number"], how="left")
    return df_final

sampled_df_with_coverage = llm_coverage_at_scale_multithreaded(
    sampled_df_with_summaries,
    system_prompt_ts_coverage,
    user_prompt_ts_coverage,
    config,
    max_workers = 8 if config["theme_summary_provider"] == "togetherai" else 128
)

# Rename columns to distinguish from other metrics
sampled_df_with_coverage = sampled_df_with_coverage.rename(columns={
    'answer': 'coverage_answer',
    'reasoning': 'coverage_reasoning',
    'llm_output': 'coverage_llm_output'
})

coverage_path_parquet = valohai.outputs().path('sampled_df_with_coverage.parquet')
sampled_df_with_coverage.to_parquet(coverage_path_parquet, index=False)

# Group by dataset_number and get coverage answer counts
summarised_coverage_results = sampled_df_with_coverage.groupby('dataset_number')['coverage_answer'] \
    .value_counts().unstack(fill_value=0)

# Rename columns to 'answer_1', 'answer_2', 'answer_3'
summarised_coverage_results = summarised_coverage_results.rename(columns=lambda x: f"answer_{x}").reset_index()

# Add shuffle flag from config
summarised_coverage_results['shuffle'] = config["opinion_shuffle_bool"]

coverage_validation_path_csv = valohai.outputs().path('summarised_coverage_results.csv')
summarised_coverage_results.to_csv(coverage_validation_path_csv, index=False)

# 2. theme faithfulness validation
# Read prompts
with open('prompts/theme_summary_faithfullness_check_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt_ts_faithfulness = f.read()
with open('prompts/theme_summary_faithfullness_check_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt_ts_faithfulness = f.read()

# Run faithfulness validation using the same functions
sampled_df_with_faithfulness = llm_coverage_at_scale_multithreaded(
    sampled_df_with_summaries,
    system_prompt_ts_faithfulness,
    user_prompt_ts_faithfulness,
    config,
    max_workers = 8 if config["theme_summary_provider"] == "togetherai" else 128
)

# Rename columns to distinguish from coverage
sampled_df_with_faithfulness = sampled_df_with_faithfulness.rename(columns={
    'answer': 'faithfulness_answer',
    'reasoning': 'faithfulness_reasoning',
    'llm_output': 'faithfulness_llm_output'
})

# Save faithfulness results
faithfulness_path_parquet = valohai.outputs().path('sampled_df_with_faithfulness.parquet')
sampled_df_with_faithfulness.to_parquet(faithfulness_path_parquet, index=False)

# Group by dataset_number and get faithfulness answer counts
summarised_faithfulness_results = sampled_df_with_faithfulness.groupby('dataset_number')['faithfulness_answer'] \
    .value_counts().unstack(fill_value=0)

# Rename columns to 'answer_1', 'answer_2', 'answer_3'
summarised_faithfulness_results = summarised_faithfulness_results.rename(columns=lambda x: f"answer_{x}").reset_index()

# Add shuffle flag from config
summarised_faithfulness_results['shuffle'] = config["opinion_shuffle_bool"]

faithfulness_validation_path_csv = valohai.outputs().path('summarised_faithfulness_results.csv')
summarised_faithfulness_results.to_csv(faithfulness_validation_path_csv, index=False)

