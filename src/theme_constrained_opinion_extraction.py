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
max_cost = config["max_daily_cost"]

# Threading settings for step 1 (review processing only)
# Reduce workers for TogetherAI to avoid rate limits and server overload
if config['system_prompt_provider'] == 'togetherai':
    MAX_WORKERS = 100  # Conservative for TogetherAI to prevent rate limiting
else:
    model = config['system_prompt_model_list'][0]
    if model == "gpt-4o-2024-05-13":
        MAX_WORKERS = 5  # Conservative for GPT-4o to avoid 503 error
    else:
        MAX_WORKERS = 400  # OpenAI can handle higher concurrency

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

# Suppress verbose HTTP logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai._base_client").setLevel(logging.WARNING)
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)

# Utility functions
def extract_non_null_categories(review_dict):
    """
    Extract categories that have non-null data from a review dictionary.
    
    Args:
        review_dict (dict): Dictionary containing category names as keys and their data as values
        
    Returns:
        list: List of category names that have non-null values
    """
    return [category for category, data in review_dict.items() if data is not None]

def filter_non_null_categories(review_dict):
    """
    Filter out categories with null values from a review dictionary.
    
    Args:
        review_dict (dict): Dictionary containing category names as keys and their data as values
        
    Returns:
        dict: Dictionary containing only categories with non-null values
    """
    return {category: data for category, data in review_dict.items() if data is not None}

def merge_filtered_outputs(output):
    """
    Merge filtered outputs from multiple iterations into a consolidated dictionary.
    
    Takes output from multiple iterations and merges them, giving priority to the first
    occurrence of each category across iterations.
    
    Args:
        output (dict): Dictionary containing filtered outputs from multiple iterations,
                      with keys like 'filtered_non_null_data_json_run1', 'filtered_non_null_data_json_run2', etc.
                      
    Returns:
        dict: Consolidated model output with each category appearing only once
    """
    consolidated_model_output = {}
    sorted_keys = sorted(
        [k for k in output if k.startswith('filtered_non_null_data_json_run')],
        key=lambda x: int(x.split('_run')[-1])
    )
    
    for key in sorted_keys:
        current_run = output[key]
        for category, data in current_run.items():
            if category not in consolidated_model_output:
                consolidated_model_output[category] = data
    return consolidated_model_output

# Step 1 specific functions (converted to synchronous)
def process_review_iteration(review_text, iteration, system_prompt, user_prompt, model, provider, dataset_name):
    """
    Process a single iteration of review analysis using LLM model.
    
    This function takes a review text and processes it through the LLM model to extract
    category-based themes and opinions. It handles JSON parsing and extracts non-null categories.
    
    Args:
        review_text (str): The review text to be analyzed
        iteration (int): The iteration number (for tracking and logging)
        system_prompt (str): The system prompt to guide the model's behavior
        user_prompt (str): The user prompt template (will be formatted with review_text)
        model (str): The model name to use
        provider (str): The provider to use ('openai' or 'togetherai')
        dataset_name (str): The dataset name ('space' or 'peersum')
        
    Returns:
        dict: Dictionary containing:
            - iteration (int): The iteration number
            - review_data_json (dict): Complete JSON response from the model
            - model_output_list (list): List of categories with non-null data
            - filtered_non_null_data_json (dict): Dictionary with only non-null categories
            - token_usage_this_iteration (dict): Token usage statistics for this call
            
    Raises:
        ValueError: If the model response is not valid JSON
    """
    user_prompt_updated = user_prompt.format(review_text=review_text)

    try:
        model_response, output, token_usage_this_call = llm_model_call_with_schema(
            system_prompt, user_prompt_updated, model, provider, stage='initial_model_run', call_step="step 1", dataset_name=dataset_name
        )
    except Exception as e:
        import traceback
        logger.error(f"LLM call failed in iteration {iteration}: {type(e).__name__}: {e}")
        logger.error(f"Call parameters: model={model}, provider={provider}")
        logger.error(f"Full traceback:\n{traceback.format_exc()}")
        raise

    try:
        # print("output: ", output)
        review_data_json = json.loads(output)
        # print("review_data_json: ", review_data_json)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON response in iteration {iteration}: {output}")

    model_output_list = extract_non_null_categories(review_data_json)
    filtered_non_null_data_json = filter_non_null_categories(review_data_json)

    return {
        "iteration": iteration,
        "review_data_json": review_data_json,
        "model_output_list": model_output_list,
        "filtered_non_null_data_json": filtered_non_null_data_json,
        "token_usage_this_iteration": token_usage_this_call
    }

def process_review_multiple_iterations_parallel(
    review_text, num_iterations, system_prompt_list, user_prompt, model_list, provider, dataset_name, shuffle=False, use_first_model_only=True    
):
    """
    Process a single review through multiple iterations in parallel to improve extraction accuracy.
    
    This function runs the same review text through multiple iterations using potentially different
    system prompts and models. The iterations run in parallel for efficiency, and results are
    aggregated to provide comprehensive category extraction.
    
    Args:
        review_text (str): The review text to be analyzed
        num_iterations (int): Number of iterations to run
        system_prompt_list (list): List of system prompts to use
        user_prompt (str): The user prompt template
        model_list (list): List of model names to use
        provider (str): The provider to use ('openai' or 'togetherai')
        dataset_name (str): The dataset name ('space' or 'peersum')
        shuffle (bool, optional): Whether to cycle through different prompts. Defaults to False.
        use_first_model_only (bool, optional): Whether to use only the first model. Defaults to True.
        
    Returns:
        tuple: Contains:
            - all_outputs (dict): Raw outputs from all iterations
            - review_categories_all_iter (set): Set of all categories found across iterations
            - total_tokens_for_review_initial_runs (dict): Aggregated token usage statistics
            - successful_iterations (int): Number of successfully completed iterations
    """
    all_outputs = {}
    review_categories_all_iter = set()
    
    total_tokens_for_review_initial_runs = {
        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "api_calls": 0
    }

    if shuffle:
        prompts_for_runs = (system_prompt_list * ((num_iterations // len(system_prompt_list)) + 1))[:num_iterations]
    else:
        prompts_for_runs = [system_prompt_list[0]] * num_iterations

    if use_first_model_only:
        models_for_runs = [model_list[0]] * num_iterations
    else:
        models_for_runs = (model_list * ((num_iterations // len(model_list)) + 1))[:num_iterations]
    
    # Use ThreadPoolExecutor for parallel iterations (max 3 iterations)
    successful_iterations = 0  # Track successful completions
    with ThreadPoolExecutor(max_workers=num_iterations) as executor:
        futures = []
        for i in range(num_iterations):
            future = executor.submit(
                process_review_iteration,
                review_text, i + 1, prompts_for_runs[i], user_prompt, models_for_runs[i], provider, dataset_name
            )
            futures.append(future)
        
        # Collect results as they complete
        for future in as_completed(futures):
            try:
                result = future.result(timeout=60)  # 60 second timeout per iteration
                i = result["iteration"]
                all_outputs[f"review_data_json_run_{i}"] = result["review_data_json"]
                all_outputs[f"model_output_list_run_{i}"] = result["model_output_list"]
                all_outputs[f"filtered_non_null_data_json_run{i}"] = result["filtered_non_null_data_json"]
                review_categories_all_iter.update(result["model_output_list"])
                
                for key, value in result["token_usage_this_iteration"].items():
                    if key != "call_step":
                        total_tokens_for_review_initial_runs[key] += value
                
                successful_iterations += 1  # Count successful completion
            except Exception as e:
                import traceback
                logger.error(f"Iteration {result.get('iteration', 'unknown') if isinstance(result, dict) else 'unknown'} failed: {type(e).__name__}: {e}")
                logger.error(f"Full traceback:\n{traceback.format_exc()}")
                continue

    return all_outputs, review_categories_all_iter, total_tokens_for_review_initial_runs, successful_iterations

def process_single_review_step1(reviewid, reqd_df_subset, system_prompt_list, user_prompt, system_prompt_model_list, shuffle, use_first_model_only, dataset_name):
    """
    Process a single review through Step 1: Theme extraction with multiple iterations.
    
    This function handles the complete processing of a single review, including:
    - Dynamic iteration count based on review length
    - Multiple parallel iterations for better accuracy
    - Result consolidation and token tracking
    - Comprehensive logging and error handling
    
    Args:
        reviewid (str): Unique identifier for the review
        reqd_df_subset (pd.DataFrame): DataFrame containing review data
        system_prompt_list (list): List of system prompts to use
        user_prompt (str): User prompt template
        system_prompt_model_list (list): List of model names to use
        shuffle (bool): Whether to shuffle prompts across iterations
        use_first_model_only (bool): Whether to use only the first model
        dataset_name (str): The dataset name ('space' or 'peersum')
        
    Returns:
        dict or None: Dictionary containing:
            - reviewid (str): The review identifier
            - review_text (str): Original review text
            - raw_model_output_all_iter (dict): Raw outputs from all iterations
            - review_categories_all_iter (list): All categories found across iterations
            - consolidated_model_output (str): JSON string of consolidated output
            - step_1_tokens (dict): Token usage statistics
            - word_count (int): Number of words in the review
            - iterations_used (int): Number of iterations performed
            - successful_iterations (int): Number of successful iterations
        Returns None if processing fails.
    """
    logger.info(f"START Step 1: Processing review {reviewid}")
    start_time = time.time()
    
    try:
        review_row = reqd_df_subset[reqd_df_subset['userreviewid'] == reviewid]
        review_text = review_row['reviewtext'].values[0]
        productcode = review_row['productcode'].values[0] if 'productcode' in review_row.columns else None
        data_type = review_row['data_type'].values[0] if 'data_type' in review_row.columns else None
        
        # Dynamic iteration count based on review length
        word_count = len(review_text.split()) if review_text else 0
        dynamic_iterations = config["num_iterations_word_count_less_than_30"] if word_count <= 30 else config["num_iterations_word_count_greater_than_30"]
        logger.info(f"Review {reviewid}: {word_count} words, using {dynamic_iterations} iterations")
        
        # Process review iterations (already synchronous)
        provider = config['system_prompt_provider']
        raw_model_output_all_iter, review_categories_all_iter, initial_run_tokens, successful_iterations = process_review_multiple_iterations_parallel(
            review_text, dynamic_iterations, system_prompt_list, user_prompt,
            model_list=system_prompt_model_list, provider=provider, dataset_name=dataset_name, shuffle=shuffle, use_first_model_only=use_first_model_only
        )
        
        consolidated_model_output = merge_filtered_outputs(raw_model_output_all_iter)
        
        duration = time.time() - start_time
        logger.info(f"SUCCESS Step 1: Review {reviewid} processed in {duration:.2f} seconds - {successful_iterations}/{dynamic_iterations} iterations successful")
        
        return {
            'reviewid': reviewid,
            'productcode': productcode,
            'data_type': data_type,
            'review_text': review_text,
            'raw_model_output_all_iter': raw_model_output_all_iter,
            'review_categories_all_iter': list(set(review_categories_all_iter)),
            'consolidated_model_output': json.dumps(consolidated_model_output, indent=2),
            'step_1_tokens': initial_run_tokens,
            'word_count': word_count,
            'iterations_used': dynamic_iterations,
            'successful_iterations': successful_iterations
        }
        
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"ERROR Step 1: Review {reviewid} failed with exception: {e} after {duration:.2f} seconds")
        return None

def run_step1_pipeline(
    review_ids,
    reqd_df_subset,
    system_prompt_list,
    user_prompt,
    system_prompt_model_list,
    shuffle,
    use_first_model_only,
    dataset_name,
):
    """
    Execute the complete Step 1 pipeline: process all reviews through theme extraction in parallel.
    
    This function orchestrates the processing of multiple reviews in parallel, each going through
    multiple iterations for theme extraction. It provides comprehensive tracking of success rates,
    optimization statistics, and performance metrics.
    
    Features:
    - Parallel processing of multiple reviews (up to MAX_WORKERS)
    - Dynamic iteration optimization based on review length
    - Comprehensive error tracking and retry logic
    - Detailed performance and optimization statistics
    - Token usage tracking across all operations
    
    Args:
        review_ids (list): List of review IDs to process
        reqd_df_subset (pd.DataFrame): DataFrame containing review data
        system_prompt_list (list): List of system prompts for theme extraction
        user_prompt (str): User prompt template
        system_prompt_model_list (list): List of OpenAI model names to use
        shuffle (bool): Whether to shuffle prompts across iterations
        use_first_model_only (bool): Whether to use only the first model
        dataset_name (str): The dataset name ('space' or 'peersum')
        
    Returns:
        tuple: Contains:
            - successful_reviews (list): List of successfully processed review dictionaries
            - failed_reviews (list): List of failed review information with error details
            - overall_step_1_tracker (dict): Aggregated token usage statistics across all reviews
            
    The function also logs detailed statistics about:
    - Processing time and success rates
    - Iteration optimization (1 vs 2 vs 3 iterations based on word count)
    - Token usage and estimated cost savings
    - Performance metrics and average processing time per review
    """
    logger.info(f"Starting Step 1: Processing {len(review_ids)} reviews...")
    start_time = time.time()
    
    # Process all reviews using ThreadPoolExecutor
    successful_reviews = []
    failed_reviews = []
    overall_step_1_tracker = {
        "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "api_calls": 0
    }
    
    # Track optimization statistics
    iteration_stats = {"1_iteration": 0, "2_iterations": 0, "3_iterations": 0, "total_words_1_iter": 0, "total_words_2_iter": 0, "total_words_3_iter": 0, "total_successful_iterations": 0, "total_attempted_iterations": 0}
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all review processing tasks
        futures = {}
        for reviewid in review_ids:
            future = executor.submit(
                process_single_review_step1,
                reviewid, reqd_df_subset, system_prompt_list, user_prompt,
                system_prompt_model_list, shuffle, use_first_model_only, dataset_name
            )
            futures[future] = reviewid
        
        # Collect results as they complete
        for future in as_completed(futures):
            reviewid = futures[future]
            try:
                result = future.result(timeout=120)  # 2 minute timeout per review
                
                if result is None:
                    failed_reviews.append({
                        'reviewid': reviewid,
                        'error_type': 'ProcessingError',
                        'error_message': 'Review processing returned None'
                    })
                    logger.error(f"Review {reviewid} failed: processing returned None")
                else:
                    successful_reviews.append(result)
                    
                    # Aggregate step 1 tokens
                    for key, value in result['step_1_tokens'].items():
                        overall_step_1_tracker[key] += value
                    
                    # Track optimization statistics
                    word_count = result.get('word_count', 0)
                    iterations_used = result.get('iterations_used', 3)
                    successful_iterations = result.get('successful_iterations', 0)
                    
                    # Track attempted vs successful iterations
                    iteration_stats["total_attempted_iterations"] += iterations_used
                    iteration_stats["total_successful_iterations"] += successful_iterations
                    
                    if iterations_used == 1:
                        iteration_stats["1_iteration"] += 1
                        iteration_stats["total_words_1_iter"] += word_count
                    elif iterations_used == 2:
                        iteration_stats["2_iterations"] += 1
                        iteration_stats["total_words_2_iter"] += word_count
                    else:  # 3 iterations (default)
                        iteration_stats["3_iterations"] += 1
                        iteration_stats["total_words_3_iter"] += word_count
                        
            except Exception as e:
                failed_reviews.append({
                    'reviewid': reviewid,
                    'error_type': type(e).__name__,
                    'error_message': str(e)
                })
                logger.error(f"Review {reviewid} failed with {type(e).__name__}: {e}")
    
    duration = time.time() - start_time
    logger.info(f"Step 1 complete! {len(successful_reviews)} reviews processed successfully, {len(failed_reviews)} failed in {duration:.2f} seconds")
    if len(successful_reviews) > 0:
        logger.info(f"Average time per successful review: {duration/len(successful_reviews):.2f} seconds")
    
    # Log optimization statistics
    total_reviews = iteration_stats["1_iteration"] + iteration_stats["2_iterations"] + iteration_stats["3_iterations"]
    if total_reviews > 0:
        logger.info(f"=== OPTIMIZATION STATISTICS ===")
        logger.info(f"Reviews with 1 iteration (< 30 words): {iteration_stats['1_iteration']} ({iteration_stats['1_iteration']/total_reviews*100:.1f}%)")
        logger.info(f"Reviews with 2 iterations: {iteration_stats['2_iterations']} ({iteration_stats['2_iterations']/total_reviews*100:.1f}%)")
        logger.info(f"Reviews with 3 iterations (≥ 30 words): {iteration_stats['3_iterations']} ({iteration_stats['3_iterations']/total_reviews*100:.1f}%)")
        
        # Log successful iteration statistics
        success_rate = (iteration_stats["total_successful_iterations"] / iteration_stats["total_attempted_iterations"]) * 100 if iteration_stats["total_attempted_iterations"] > 0 else 0
        logger.info(f"=== SUCCESS RATE STATISTICS ===")
        logger.info(f"Total attempted iterations: {iteration_stats['total_attempted_iterations']}")
        logger.info(f"Total successful iterations: {iteration_stats['total_successful_iterations']}")
        logger.info(f"Overall success rate: {success_rate:.1f}%")
        
        if iteration_stats["1_iteration"] > 0:
            avg_words_1_iter = iteration_stats["total_words_1_iter"] / iteration_stats["1_iteration"]
            logger.info(f"Average words for 1-iteration reviews: {avg_words_1_iter:.1f}")
        if iteration_stats["2_iterations"] > 0:
            avg_words_2_iter = iteration_stats["total_words_2_iter"] / iteration_stats["2_iterations"]
            logger.info(f"Average words for 2-iteration reviews: {avg_words_2_iter:.1f}")
        if iteration_stats["3_iterations"] > 0:
            avg_words_3_iter = iteration_stats["total_words_3_iter"] / iteration_stats["3_iterations"]
            logger.info(f"Average words for 3-iteration reviews: {avg_words_3_iter:.1f}")
        
        # Calculate estimated time savings
        potential_extra_iterations = iteration_stats["1_iteration"] + iteration_stats["2_iterations"]  # Reviews that could have had more iterations
        estimated_time_saved = potential_extra_iterations * (duration / (total_reviews * 2))  # Rough estimate
        logger.info(f"Estimated time saved by optimization: {estimated_time_saved:.1f} seconds ({estimated_time_saved/60:.1f} minutes)")
    
    return successful_reviews, failed_reviews, overall_step_1_tracker

# Main execution
if __name__ == "__main__":
    # Load data
    reviews_data = pd.read_parquet(valohai.inputs("data_all_reviews").path())
    reviews_data = reviews_data.rename(columns = {'reviewid' : 'userreviewid'})
    print("Shape of input data before filtering", reviews_data.shape)
    reviews_data = reviews_data[reviews_data['data_type'] == 'test']
    print("Shape of input data after filtering", reviews_data.shape)
    # reviews_data = reviews_data.sample(n=20, random_state=42)
    # reviews_data = reviews_data[reviews_data['productcode'].isin(['100585', '100597'])]
    # print("Shape of input data after filtering", reviews_data.shape)

    dataset_name = valohai.parameters("datasetname").value
    print(f"Dataset name: {dataset_name}")
    model_name = valohai.parameters("modelname").value
    print(f"Model name: {model_name}")
    
    if dataset_name == 'peersum_annotated':
        with open('prompts/peersum/final_theme_extraction/peersum_final_theme_extraction_system_prompt_v1.txt', 'r', encoding='utf-8') as f:
            system_prompt_v1 = f.read()
        with open('prompts/peersum/final_theme_extraction/peersum_final_theme_extraction_system_prompt_v2.txt', 'r', encoding='utf-8') as f:
            system_prompt_v2 = f.read()
        with open('prompts/peersum/final_theme_extraction/peersum_final_theme_extraction_system_prompt_v3.txt', 'r', encoding='utf-8') as f:
            system_prompt_v3 = f.read()
        with open('prompts/peersum/final_theme_extraction/peersum_final_theme_extraction_user_prompt.txt', 'r', encoding='utf-8') as f:
            user_prompt = f.read()
    else:
        with open(f'prompts/{dataset_name}/final_theme_extraction/{dataset_name}_final_theme_extraction_system_prompt_v1.txt', 'r', encoding='utf-8') as f:
            system_prompt_v1 = f.read()
        with open(f'prompts/{dataset_name}/final_theme_extraction/{dataset_name}_final_theme_extraction_system_prompt_v2.txt', 'r', encoding='utf-8') as f:
            system_prompt_v2 = f.read()
        with open(f'prompts/{dataset_name}/final_theme_extraction/{dataset_name}_final_theme_extraction_system_prompt_v3.txt', 'r', encoding='utf-8') as f:
            system_prompt_v3 = f.read()
        with open(f'prompts/{dataset_name}/final_theme_extraction/{dataset_name}_final_theme_extraction_user_prompt.txt', 'r', encoding='utf-8') as f:
            user_prompt = f.read()
        

    # Calculate cost
    total_cost = calculate_openai_cost(
        system_prompt_v1, 
        user_prompt, 
        output_tokens=200, 
        input_tokens=60,
        model_name=config["model_name"], 
        cost_per_1m_input_tokens=config["cost_per_1m_input_tokens"],
        cost_per_1m_output_tokens=config["cost_per_1m_output_tokens"],
        number_of_api_calls=len(reviews_data) * 3
    )
    print(f"The estimated total cost of using the OpenAI model is: ${total_cost:.2f}")
    assert total_cost <= max_cost, f"({total_cost}) is greater than {max_cost}"

    # Process reviews
    list_review_ids = reviews_data['userreviewid'].unique().tolist()
    print(f"Processing {len(list_review_ids)} reviews in Step 1...")
    system_prompt_list = [system_prompt_v1, system_prompt_v2, system_prompt_v3]

    # Run step 1 pipeline (synchronous)
    successful_reviews, failed_reviews, overall_step_1_summary = run_step1_pipeline(
        review_ids=list_review_ids,
        reqd_df_subset=reviews_data,
        system_prompt_list=system_prompt_list,
        user_prompt=user_prompt,
        system_prompt_model_list=config["system_prompt_model_list"],
        shuffle=True,
        use_first_model_only=True,
        dataset_name=dataset_name,
    )

    # Convert successful reviews to DataFrame and save
    if successful_reviews:
        step1_df = pd.DataFrame(successful_reviews)
        step1_df["raw_model_output_all_iter"] = step1_df["raw_model_output_all_iter"].apply(json.dumps)
        # consolidated_model_output is already JSON string from the result dictionary, no need to convert again
        print(f"Shape of step 1 output DataFrame: {step1_df.shape}")

        # Save step 1 results (input for step 2)
        # Add model name to filename for differentiation (use first model from list)
        # Extract model name after provider prefix (e.g., "meta-llama/Model-Name" -> "Model_Name")
        full_model_name = config['system_prompt_model_list'][0]
        model_name_only = full_model_name.split('/')[-1] if '/' in full_model_name else full_model_name
        model_name_safe = model_name_only.replace('-', '_')
        step1_save_path = valohai.outputs().path(f'extract_final_themes_output_{model_name}_{dataset_name}.parquet')
        step1_df.to_parquet(step1_save_path, index=False)
        create_alias(step1_save_path, f'extract_final_themes_output_{model_name}_{dataset_name}_current')
    else:
        print("No successful reviews to save!")

    # Save failed reviews for analysis and potential retry
    if failed_reviews:
        failed_df = pd.DataFrame(failed_reviews)
        failed_save_path = valohai.outputs().path('step1_failed_reviews.csv')
        failed_df.to_csv(failed_save_path, index=False)
        create_alias(failed_save_path, 'step1_failed_reviews_current')
        print(f"Saved {len(failed_reviews)} failed reviews to: {failed_save_path}")
        
        # Also save just the review IDs for easy retry
        failed_ids_path = valohai.outputs().path('step1_failed_review_ids.txt')
        with open(failed_ids_path, 'w') as f:
            for review in failed_reviews:
                f.write(f"{review['reviewid']}\n")
        print(f"Saved failed review IDs to: {failed_ids_path}")

    # Save token summary for step 1
    token_summary_data = [{"call_type": "step 1", **overall_step_1_summary}]
    token_summary_df = pd.DataFrame(token_summary_data)
    token_summary_save_path = valohai.outputs().path('step1_token_summary.csv')
    token_summary_df.to_csv(token_summary_save_path, index=False)
    create_alias(token_summary_save_path, 'step1_token_summary_current')

    print(f"Step 1 complete! Processed {len(successful_reviews)} reviews successfully, {len(failed_reviews)} failed.")
    if successful_reviews:
        print(f"Successful output saved to: {step1_save_path}")
    if failed_reviews:
        print(f"Failed reviews saved to: {failed_save_path}")