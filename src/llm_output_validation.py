import time
import valohai
import pandas as pd
import json
import os
from openai import OpenAI  # Switch to synchronous OpenAI
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from utils import create_alias
from utils.auth import init_secrets
from utils import get_config
from utils.project_utils import calculate_openai_cost, llm_model_call_with_schema

# Initialize secrets
init_secrets()

logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")

config = get_config()

# Threading settings for step 2 (validation only)
# Reduce workers for TogetherAI to avoid rate limits and server overload
if config['validate_prompt_provider'] == 'togetherai':
    MAX_WORKERS = 50  # Conservative for TogetherAI to prevent rate limiting
else:
    model = config['validate_prompt_model'][0]
    if model == "gpt-4o-2024-05-13":
        MAX_WORKERS = 1  # Conservative for GPT-4o to avoid 503 error
    else:
        MAX_WORKERS = 200  # OpenAI can handle higher concurrency

# Setup logger
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("step2_pipeline_trace.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress verbose HTTP logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai._base_client").setLevel(logging.WARNING)
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)

# Utility functions
def reconstruct_model_output_post_validation(validated_items):
    """
    Reconstruct model output from validated items after validation step.
    
    Takes a list of validated category-content pairs and reconstructs them into
    a consolidated dictionary format. If multiple items exist for the same category,
    they are grouped into a list.
    
    Args:
        validated_items (list): List of dictionaries, each containing a single 
                               category-content pair that passed validation
    
    Returns:
        dict: Reconstructed model output with categories as keys and content as values.
              Multiple items for same category are stored as lists.
    
    Example:
        Input: [{'category1': 'content1'}, {'category2': 'content2'}, {'category1': 'content3'}]
        Output: {'category1': ['content1', 'content3'], 'category2': 'content2'}
    """
    output = {}
    for item in validated_items:
        for category, content in item.items():
            if category not in output:
                output[category] = content
            else:
                if isinstance(output[category], dict):
                    output[category] = [output[category]]
                output[category].append(content)
    return output

def extract_flat_outputs(consolidated_model_output):
    """
    Extract and flatten model outputs into a list of single category-content pairs.
    
    Takes a consolidated model output dictionary and breaks it down into individual
    category-content pairs. If a category has multiple values (list), each value
    is extracted as a separate item.
    
    Args:
        consolidated_model_output (dict): Dictionary with categories as keys and 
                                        content (dict or list) as values
    
    Returns:
        list: List of dictionaries, each containing a single category-content pair
    
    Example:
        Input: {'category1': {'aspect': 'value'}, 'category2': [{'aspect1': 'val1'}, {'aspect2': 'val2'}]}
        Output: [{'category1': {'aspect': 'value'}}, {'category2': {'aspect1': 'val1'}}, {'category2': {'aspect2': 'val2'}}]
    """
    flat_list = []
    for category, value in consolidated_model_output.items():
        if isinstance(value, list):
            for item in value:
                flat_list.append({category: item})
        else:
            flat_list.append({category: value})
    return flat_list

def format_consolidated_model_output(consolidated_model_output):
    """
    Format consolidated model output as clean, indented JSON.
    
    Converts the dictionary to a properly formatted JSON string with proper
    indentation for readability and storage.
    
    Args:
        consolidated_model_output (dict): Dictionary containing model output data
    
    Returns:
        str: Formatted JSON string with 2-space indentation and UTF-8 encoding
    """
    return json.dumps(consolidated_model_output, indent=2, ensure_ascii=False)

def format_model_reasoning_dict(model_reasoning_dict):
    """
    Format model reasoning explanations into a readable string format.
    
    Takes a dictionary of category explanations and formats them into a
    multi-line string with proper indentation for each category's reasoning.
    
    Args:
        model_reasoning_dict (dict): Dictionary with categories as keys and 
                                   explanations (str or list) as values
    
    Returns:
        str: Formatted string with category names and indented explanations
    
    Example:
        Input: {'category1': 'explanation1', 'category2': ['exp1', 'exp2']}
        Output: "category1:\n  explanation1\n\ncategory2:\n  exp1\n  exp2"
    """
    formatted = []
    for category, explanation in model_reasoning_dict.items():
        if isinstance(explanation, list):
            formatted.append(f"{category}:\n  " + "\n  ".join(explanation))
        else:
            formatted.append(f"{category}:\n  {explanation}")
    return "\n\n".join(formatted)

# Step 2 specific functions (converted to synchronous)
def binary_validation_check(flat_item, category_definition_dict, review_text, validate_user_prompt, validate_system_prompt, model, provider):
    """
    Perform binary validation check for a single category-content pair.
    
    Uses the LLM to validate whether a specific aspect-opinion extraction for a category
    is correct based on the review text and category definition. Returns a yes/no answer
    along with reasoning and token usage.
    
    Args:
        flat_item (dict): Single category-content pair to validate
        category_definition_dict (dict): Dictionary mapping categories to their definitions
        review_text (str): Original review text being analyzed
        validate_user_prompt (str): Template for validation user prompt with placeholders
        validate_system_prompt (str): System prompt for validation task
        model (str): Model name to use for validation
        provider (str): Provider to use ('openai' or 'togetherai')
    
    Returns:
        tuple: (is_valid: bool, reasoning: str, token_usage: dict)
            - is_valid: Whether the validation passed (starts with "yes")
            - reasoning: Model's explanation for the validation decision
            - token_usage: Dictionary with token consumption metrics
    """
    for category, value in flat_item.items():
        prompt = validate_user_prompt.format(
            category_name=category,
            category_definition=category_definition_dict[category],
            review=review_text,
            model_output=value
        )
        _, output, token_usage_this_call = llm_model_call_with_schema(
            system_prompt=validate_system_prompt,
            user_prompt=prompt,
            model=model,
            provider=provider,
            stage='validation',
            call_step="step 2"
        )
        return output.strip().lower().startswith("yes"), output, token_usage_this_call

def process_single_validation_task(validation_item, category_definition_dict, validate_user_prompt, validate_system_prompt, validate_prompt_model, provider):
    """
    Process a single validation task for one category-content pair.
    
    Executes the binary validation check for a specific category's extracted content
    and returns structured results including validation outcome, reasoning, and metrics.
    Handles exceptions gracefully and logs errors.
    
    Args:
        validation_item (tuple): Contains (reviewid, review_text, item, review_cat, value)
        category_definition_dict (dict): Category definitions for validation prompts
        validate_user_prompt (str): User prompt template for validation
        validate_system_prompt (str): System prompt for validation
        validate_prompt_model (str): OpenAI model to use for validation
    
    Returns:
        dict or None: Validation result containing reviewid, category, value, validation
                     outcome, reasoning, and token usage. None if validation fails.
    
    Example:
        Returns: {
            'reviewid': 'R123',
            'review_cat': 'price',
            'value': {'aspect': 'cost', 'opinion': 'expensive'},
            'is_valid': True,
            'model_output_text': 'Yes, this extraction is correct...',
            'validation_run_tokens': {'input_tokens': 50, 'output_tokens': 20, ...}
        }
    """
    reviewid, review_text, item, review_cat, value = validation_item
    
    try:
        is_valid, model_output_text, validation_run_tokens = binary_validation_check(
            flat_item={review_cat: value},
            category_definition_dict=category_definition_dict,
            review_text=review_text,
            validate_user_prompt=validate_user_prompt,
            validate_system_prompt=validate_system_prompt,
            model=validate_prompt_model,
            provider=provider
        )
        
        return {
            'reviewid': reviewid,
            'review_cat': review_cat,
            'value': value,
            'is_valid': is_valid,
            'model_output_text': model_output_text,
            'validation_run_tokens': validation_run_tokens
        }
        
    except Exception as e:
        logger.error(f"ERROR Validation: Review {reviewid}, Category '{review_cat}' failed with exception after all retry attempts: {e}")
        return None

def process_single_review_validation(review_data, category_definition_dict, validate_user_prompt, validate_system_prompt, validate_prompt_model):
    """
    Process validation for a single review with internal parallelization for categories.
    
    Takes a review's step 1 output and validates each extracted category-content pair
    using parallel processing. Aggregates results and maintains comprehensive metrics
    for accepted/rejected categories, token usage, and validation reasoning.
    
    Args:
        review_data (dict): Single review data containing reviewid, review_text, and 
                          consolidated_model_output from step 1
        category_definition_dict (dict): Category definitions for validation prompts
        validate_user_prompt (str): User prompt template for validation
        validate_system_prompt (str): System prompt for validation
        validate_prompt_model (str): OpenAI model to use for validation
    
    Returns:
        dict or None: Complete validation results for the review including:
            - reviewid, review_text: Original review information
            - consolidated_model_output: Original step 1 output (formatted)
            - accepted_categories/rejected_categories: Lists of validation results
            - model_reasoning: Formatted validation explanations
            - consolidated_model_output_updated: Post-validation filtered output
            - step_2_tokens: Aggregated token usage for this review
            - total_categories_count: Number of categories processed
            - failed_openai_categories: Categories that failed validation API calls
        Returns None if processing fails completely.
    """
    reviewid = review_data['reviewid']
    review_text = review_data['review_text']
    
    logger.info(f"START Step 2: Processing review {reviewid}")
    start_time = time.time()
    
    try:
        # Parse consolidated_model_output
        consolidated_model_output_raw = review_data['consolidated_model_output']
        if isinstance(consolidated_model_output_raw, str):
            consolidated_model_output_dict = json.loads(consolidated_model_output_raw)
        else:
            consolidated_model_output_dict = consolidated_model_output_raw
        
        # Get flat outputs for validation
        flat_outputs = extract_flat_outputs(consolidated_model_output_dict)
        
        # Create validation tasks for this review's categories
        validation_tasks = []
        for item in flat_outputs:
            for review_cat, value in item.items():
                validation_item = (reviewid, review_text, item, review_cat, value)
                validation_tasks.append(validation_item)
        
        logger.info(f"Review {reviewid}: Processing {len(validation_tasks)} category validations")
        
        # Process category validations in parallel for this review
        validation_results = []
        failed_category_tasks = []
        
        # Handle case when there are no validation tasks (empty categories)
        if len(validation_tasks) > 0:
            with ThreadPoolExecutor(max_workers=min(len(validation_tasks), 20)) as executor:  # Limit per-review parallelism
                futures = {}
                provider = config['validate_prompt_provider']
                for validation_item in validation_tasks:
                    future = executor.submit(
                        process_single_validation_task,
                        validation_item, category_definition_dict, validate_user_prompt,
                        validate_system_prompt, validate_prompt_model, provider
                    )
                    futures[future] = validation_item
                
                # Collect results for this review
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=60)
                        if result is not None:
                            validation_results.append(result)
                        else:
                            validation_item = futures[future]
                            failed_category_tasks.append(validation_item)
                    except Exception as e:
                        validation_item = futures[future]
                        logger.error(f"Category validation failed for review {reviewid}: {e}")
                        failed_category_tasks.append(validation_item)
        else:
            # No validation tasks - review has no categories to validate
            logger.info(f"Review {reviewid}: No categories to validate (empty review_categories_all_iter)")
        
        # Process results for this review
        total_categories_count = len(consolidated_model_output_dict)
        accepted_categories = []
        rejected_categories = []
        model_reasoning_dict = {}
        validated_items = []
        step_2_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "api_calls": 0}
        failed_openai_categories = []
        
        # Process successful validations
        for validation in validation_results:
            review_cat = validation['review_cat']
            value = validation['value']
            is_valid = validation['is_valid']
            model_output_text = validation['model_output_text']
            
            # Aggregate step 2 tokens
            for key, val in validation['validation_run_tokens'].items():
                if key in step_2_tokens:
                    step_2_tokens[key] += val
            
            if review_cat not in model_reasoning_dict:
                model_reasoning_dict[review_cat] = [model_output_text]
            else:
                model_reasoning_dict[review_cat].append(model_output_text)
            
            if is_valid:
                accepted_categories.append(review_cat)
                validated_items.append({review_cat: value})
            else:
                rejected_categories.append(review_cat)
        
        # Process failed tasks
        for failed_task in failed_category_tasks:
            _, _, _, review_cat, _ = failed_task
            failed_openai_categories.append(review_cat)
        
        consolidated_model_output_updated = reconstruct_model_output_post_validation(validated_items)
        
        duration = time.time() - start_time
        logger.info(f"SUCCESS Step 2: Review {reviewid} processed in {duration:.2f} seconds - {len(validation_results)}/{len(validation_tasks)} validations successful")
        
        return {
            'reviewid': reviewid,
            'productcode': review_data.get('productcode'),
            'data_type': review_data.get('data_type'),
            'review_text': review_data['review_text'],
            'review_categories_all_iter': review_data['review_categories_all_iter'],
            'raw_model_output_all_iter': review_data['raw_model_output_all_iter'],
            'consolidated_model_output': format_consolidated_model_output(consolidated_model_output_dict),
            'accepted_categories': list(set(accepted_categories)),
            'rejected_categories': list(set(rejected_categories)),
            'model_reasoning': format_model_reasoning_dict(model_reasoning_dict),
            'consolidated_model_output_updated': format_consolidated_model_output(consolidated_model_output_updated),
            'step_2_tokens': step_2_tokens,
            'total_categories_count': total_categories_count,
            'failed_openai_categories': failed_openai_categories,
        }
        
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"ERROR Step 2: Review {reviewid} failed with exception: {e} after {duration:.2f} seconds")
        return None

def run_step2_pipeline(
    step1_data,
    category_definition_dict,
    validate_user_prompt,
    validate_system_prompt,
    validate_prompt_model,
):
    """
    Run step 2: Process all reviews with parallelization at review level and category level.
    
    Orchestrates the complete validation pipeline for all reviews from step 1. Uses nested
    parallelization - reviews are processed in parallel, and within each review, category
    validations are also processed in parallel. Provides comprehensive logging, error
    handling, and progress tracking.
    
    Args:
        step1_data (pd.DataFrame): DataFrame containing step 1 results with columns:
                                  reviewid, review_text, consolidated_model_output, etc.
        category_definition_dict (dict): Mapping of category names to their definitions
        validate_user_prompt (str): Template for validation user prompts
        validate_system_prompt (str): System prompt for validation tasks
        validate_prompt_model (str): OpenAI model name for validation
    
    Returns:
        tuple: (final_results: list, overall_step_2_tracker: dict)
            - final_results: List of successfully processed review validation results
            - overall_step_2_tracker: Aggregated token usage across all reviews
    
    Side Effects:
        - Logs progress and performance metrics
        - Records failed reviews with error details
        - Provides timing statistics and throughput metrics
    """
    
    logger.info(f"Starting Step 2: Processing validations for {len(step1_data)} reviews...")
    start_time = time.time()
    
    # Process all reviews in parallel
    final_results = []
    failed_reviews = []
    overall_step_2_tracker = {
        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "api_calls": 0
    }
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all review processing tasks
        futures = {}
        for _, review_data in step1_data.iterrows():
            future = executor.submit(
                process_single_review_validation,
                review_data.to_dict(), category_definition_dict, validate_user_prompt,
                validate_system_prompt, validate_prompt_model
            )
            futures[future] = review_data['reviewid']
        
        # Collect results as they complete
        for future in as_completed(futures):
            reviewid = futures[future]
            try:
                result = future.result(timeout=300)  # 5 minute timeout per review
                
                if result is None:
                    failed_reviews.append({
                        'reviewid': reviewid,
                        'error_type': 'ProcessingError',
                        'error_message': 'Review validation processing returned None'
                    })
                    logger.error(f"Review {reviewid} validation failed: processing returned None")
                else:
                    final_results.append(result)
                    
                    # Aggregate step 2 tokens
                    for key, value in result['step_2_tokens'].items():
                        overall_step_2_tracker[key] += value
                    
                    if len(final_results) % 10 == 0:
                        logger.info(f"Processed {len(final_results)} reviews successfully so far...")
                        
            except Exception as e:
                failed_reviews.append({
                    'reviewid': reviewid,
                    'error_type': type(e).__name__,
                    'error_message': str(e)
                })
                logger.error(f"Review {reviewid} validation failed with {type(e).__name__}: {e}")
    
    duration = time.time() - start_time
    logger.info(f"Step 2 complete! {len(final_results)} reviews processed successfully, {len(failed_reviews)} failed in {duration:.2f} seconds")
    if len(final_results) > 0:
        logger.info(f"Average time per successful review: {duration/len(final_results):.2f} seconds")
    
    return final_results, overall_step_2_tracker

# Main execution
if __name__ == "__main__":
    """
    Main execution script for step 2 of the review analysis pipeline.
    
    This script performs validation of the aspect-opinion extractions from step 1:
    1. Loads step 1 output data (review analysis results)
    2. Loads validation prompts and category definitions
    3. Runs comprehensive validation using LLM to verify each extraction
    4. Saves validated results and token usage metrics
    
    Input:
        - step1_output: Parquet file with review analysis results from step 1
        - prompts/validate_system_prompt_with_icl_v2.txt: System prompt for validation
        - prompts/validate_user_prompt_v1.txt: User prompt template for validation
        - prompts/category_definitions.txt: JSON file with category definitions
    
    Output:
        - llm_prompt_output_step2.parquet: Validated review analysis results
        - step2_token_summary.csv: Token usage summary for cost tracking
        
    The script uses nested parallelization for optimal performance:
        - Review-level parallelization (MAX_WORKERS reviews simultaneously)
        - Category-level parallelization (up to 20 categories per review simultaneously)
    """
    # Load step 1 output data
    step1_data = pd.read_parquet(valohai.inputs("validationinput").path())
    print(f"Loaded step 1 data with {len(step1_data)} reviews")
    # step1_data = step1_data.sample(n=20, random_state=42)
    # print("Shape of input data after filtering", step1_data.shape)

    dataset_name = valohai.parameters("datasetname").value
    model_name = valohai.parameters("modelname").value

    # Read validation prompts and category definitions
    if dataset_name == 'peersum_annotated':
        with open('prompts/peersum/final_theme_extraction/peersum_validation_system_prompt.txt', 'r', encoding='utf-8') as f:
            validate_system_prompt_with_icl_v2 = f.read()
        with open('prompts/peersum/final_theme_extraction/peersum_validation_user_prompt.txt', 'r', encoding='utf-8') as f:
            validate_user_prompt_v1 = f.read()
        with open('prompts/peersum/peersum_theme_definitions.txt', 'r', encoding='utf-8') as f:
            category_definition_dict = json.load(f)
    else:
        with open(f'prompts/{dataset_name}/final_theme_extraction/{dataset_name}_validation_system_prompt.txt', 'r', encoding='utf-8') as f:
            validate_system_prompt_with_icl_v2 = f.read()
        with open(f'prompts/{dataset_name}/final_theme_extraction/{dataset_name}_validation_user_prompt.txt', 'r', encoding='utf-8') as f:
            validate_user_prompt_v1 = f.read()
        with open(f'prompts/{dataset_name}/{dataset_name}_theme_definitions.txt', 'r', encoding='utf-8') as f:
            category_definition_dict = json.load(f)
    

    # Run step 2 pipeline (synchronous)
    final_results, overall_step_2_summary = run_step2_pipeline(
        step1_data=step1_data,
        category_definition_dict=category_definition_dict,
        validate_user_prompt=validate_user_prompt_v1,
        validate_system_prompt=validate_system_prompt_with_icl_v2,
        validate_prompt_model=config["validate_prompt_model"],
    )

    # Convert to DataFrame and save final results
    final_df = pd.DataFrame(final_results)
    
    # Save final results
    # Add model name to filename for differentiation
    # Extract model name after provider prefix (e.g., "meta-llama/Model-Name" -> "Model_Name")
    full_model_name = config['validate_prompt_model']
    model_name_only = full_model_name.split('/')[-1] if '/' in full_model_name else full_model_name
    model_name_safe = model_name_only.replace('-', '_')
    final_save_path = valohai.outputs().path(f'validation_output_{model_name}_{dataset_name}.parquet')
    final_df.to_parquet(final_save_path, index=False)
    create_alias(final_save_path, f'validation_output_{model_name}_{dataset_name}_current')

    # Save token summary for step 2
    token_summary_data = [{"call_type": "step 2", **overall_step_2_summary}]
    token_summary_df = pd.DataFrame(token_summary_data)
    token_summary_save_path = valohai.outputs().path('step2_token_summary.csv')
    token_summary_df.to_csv(token_summary_save_path, index=False)
    create_alias(token_summary_save_path, 'step2_token_summary_current')

    print(f"Step 2 complete! Final output saved to: {final_save_path}")
    print(f"Processed {len(final_results)} reviews with validations.")