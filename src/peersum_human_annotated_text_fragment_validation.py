import pandas as pd
import valohai
import json
import logging
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.project_utils import llm_model_call
from utils.push.vh_utils import get_config
from utils import create_alias

# Get config yaml as dictionary
config = get_config()

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("peersum_human_annotated_text_fragment_validation.log"),
        logging.StreamHandler()
    ]
)
model_name = valohai.parameters("modelname").value
print("Model name", model_name)

peersum_annotated_data_ze = pd.read_parquet(valohai.inputs("peersum_annotated_data_ze").path())
print("Shape of input data", peersum_annotated_data_ze.shape)

peersum_annotated_data_br = pd.read_parquet(valohai.inputs("peersum_annotated_data_br").path())
print("Shape of input data", peersum_annotated_data_br.shape)

# Read prompts
with open('prompts/peersum/data_deepdive/annotated_data_validation_system_prompt.txt', 'r', encoding='utf-8') as f:
    system_prompt = f.read()
with open('prompts/peersum/data_deepdive/annotated_data_validation_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt = f.read()
# with open('prompts/peersum/peersum_theme_definitions.txt', 'r', encoding='utf-8') as f:
    # theme_definitions = f.read()
with open('prompts/peersum/peersum_theme_definitions_from_paper.txt', 'r', encoding='utf-8') as f:
    theme_definitions = f.read()

theme_definitions_dict = json.loads(theme_definitions)


def process_row(row):
    reviewid = row.reviewid
    opinion = row.opinion
    theme = row.theme
    review_text = row.reviewtext
    theme_definition = theme_definitions_dict.get(theme)

    user_prompt_formatted = user_prompt.format(
        theme_name=theme,
        theme_definition=theme_definition,
        input_text=review_text,
        opinion=opinion
    )

    # Retry up to 3 times for valid JSON
    max_retries = 3
    for attempt in range(max_retries):
        try:
            model_response, raw_model_output, current_call_tokens = llm_model_call(
                system_prompt,
                user_prompt_formatted,
                model = config['peersum_human_annotated_text_fragment_validation_model'],
                provider = config['peersum_human_annotated_text_fragment_validation_provider']
            )

            # Parse and validate JSON
            parsed = json.loads(raw_model_output)
            
            # Handle both dict and list formats
            if isinstance(parsed, list):
                logging.warning(f"Review {reviewid} (attempt {attempt+1}): LLM returned list, taking first element")
                if len(parsed) > 0 and isinstance(parsed[0], dict):
                    parsed = parsed[0]
                else:
                    raise ValueError("List format invalid - retrying")
            
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected dict, got {type(parsed)} - retrying")
            
            # Validate required keys
            if 'output' not in parsed:
                raise ValueError("Missing 'output' key - retrying")
            
            # Success - return
            return {
                'reviewid': reviewid,
                'theme': theme,
                'opinion': opinion,
                'review_text': review_text,
                'raw_model_output': raw_model_output,
                'output': parsed.get('output'),
                'reason': parsed.get('reasoning', 'No reasoning provided'),
                'token_usage': current_call_tokens
            }
            
        except (json.JSONDecodeError, ValueError) as e:
            logging.warning(f"Review {reviewid} (attempt {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                # Final attempt failed - return error
                logging.error(f"Review {reviewid}: All {max_retries} attempts failed")
                return {
                    'reviewid': reviewid,
                    'theme': theme,
                    'opinion': opinion,
                    'review_text': review_text,
                    'raw_model_output': raw_model_output if 'raw_model_output' in locals() else '',
                    'output': 'parse_error',
                    'reason': f"Parse failed after {max_retries} attempts: {str(e)}",
                    'token_usage': current_call_tokens if 'current_call_tokens' in locals() else {
                        "input_tokens": 0, "output_tokens": 0, 
                        "total_tokens": 0, "cached_tokens": 0, "api_calls": 0
                    }
                }


def process_dataset(dataset_df, dataset_name):
    """
    Process a dataset (ZE or BR) and save results to Valohai outputs.
    
    Args:
        dataset_df: DataFrame to process
        dataset_name: Name of dataset ('ze' or 'br')
    
    Returns:
        results_df: DataFrame with validation results
        token_tracker: Dictionary with aggregated token usage
    """
    logging.info(f"\n{'='*60}")
    logging.info(f"Processing {dataset_name.upper()} dataset")
    logging.info(f"{'='*60}")
    logging.info(f"Input shape: {dataset_df.shape}")
    
    results = []
    
    # Initialize token tracker for this dataset
    token_tracker = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "api_calls": 0
    }
    
    with ThreadPoolExecutor(max_workers=100) as executor:
        futures = [
            executor.submit(process_row, row)
            for row in dataset_df.itertuples(index=False)
        ]
        
        for future in as_completed(futures):
            result = future.result()
            
            # Aggregate token usage
            for key, value in result['token_usage'].items():
                token_tracker[key] += value
            
            # Remove token_usage from result before adding to DataFrame
            result.pop('token_usage')
            results.append(result)
    
    results_df = pd.DataFrame(results)
    logging.info(f"Output shape: {results_df.shape}")
    
    # Log token usage for this dataset
    logging.info(f"Token usage: {token_tracker['total_tokens']:,} tokens ({token_tracker['api_calls']} API calls)")
    
    # Save to CSV
    output_filename = f'peersum_annotated_validation_{dataset_name}_{model_name}.csv'
    output_path = valohai.outputs().path(output_filename)
    results_df.to_csv(output_path, index=False)
    
    # Create alias
    alias_name = f'peersum_annotated_validation_{dataset_name}_{model_name}_current'
    create_alias(output_path, alias_name)
    
    logging.info(f"✅ Saved: {output_filename}")
    logging.info(f"✅ Alias: {alias_name}")
    
    return results_df, token_tracker


# Process ZE dataset
results_ze_df, tokens_ze = process_dataset(peersum_annotated_data_ze, 'ze')
print(f"\nZE Results Preview:")
print(results_ze_df.head())

# Process BR dataset
results_br_df, tokens_br = process_dataset(peersum_annotated_data_br, 'br')
print(f"\nBR Results Preview:")
print(results_br_df.head())

print(f"\nZE output value count:")
print(results_ze_df['output'].value_counts())

print(f"\nBR output value count:")
print(results_br_df['output'].value_counts())

# Create token summary with separate rows for ZE, BR, and total
token_summary_data = [
    {"dataset": "ze", **tokens_ze},
    {"dataset": "br", **tokens_br},
    {
        "dataset": "total",
        "input_tokens": tokens_ze['input_tokens'] + tokens_br['input_tokens'],
        "output_tokens": tokens_ze['output_tokens'] + tokens_br['output_tokens'],
        "total_tokens": tokens_ze['total_tokens'] + tokens_br['total_tokens'],
        "cached_tokens": tokens_ze['cached_tokens'] + tokens_br['cached_tokens'],
        "api_calls": tokens_ze['api_calls'] + tokens_br['api_calls']
    }
]

token_summary_df = pd.DataFrame(token_summary_data)
token_summary_path = valohai.outputs().path(f'peersum_annotated_validation_token_summary_{model_name}.csv')
token_summary_df.to_csv(token_summary_path, index=False)