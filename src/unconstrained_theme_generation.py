import os
import json
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import tiktoken
import argparse
from pathlib import Path
import random

DEFAULT_MODEL_NAME = "gpt-4o-mini-2024-07-18"
DEFAULT_COST_PER_1M_INPUT_TOKENS = 0.15
DEFAULT_COST_PER_1M_OUTPUT_TOKENS = 0.6
DEFAULT_MAX_DAILY_COST = 60.0

# Define the tokenizer based on the OpenAI model you are using
def count_tokens(text, model_name):
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))


def calculate_openai_cost(
    system_prompt,
    user_prompt,
    output_tokens,
    input_tokens,
    model_name,
    cost_per_1m_input_tokens,
    cost_per_1m_output_tokens,
    number_of_api_calls,
):
    """
    Calculates the cost of using an OpenAI model.

    Parameters:
    - system_prompt (str): The system prompt used in the API call.
    - user_prompt (str): The user prompt used in the API call.
    - output_tokens (int): The number of tokens generated as output by the model.
    - input_tokens (int): The number of tokens in the input (system prompt + user prompt).
    - model_name (str): The name of the model being used.
    - cost_per_1m_input_tokens (float): The cost per 1 million input tokens (in dollars).
    - cost_per_1m_output_tokens (float): The cost per 1 million output tokens (in dollars).
    - number_of_api_calls (int): The number of API calls being made.

    Returns:
    - total_cost (float): The total cost of using the OpenAI model.
    """

    # Calculate the total input tokens (system + user prompts)
    total_input_tokens = (
        count_tokens(system_prompt, model_name)
        + count_tokens(user_prompt, model_name)
        + input_tokens
    )

    # Calculate the cost for input tokens
    input_cost = (total_input_tokens / 1000000) * cost_per_1m_input_tokens

    # Calculate the cost for output tokens
    output_cost = (output_tokens / 1000000) * cost_per_1m_output_tokens

    # Total cost for one API call
    total_cost_per_call = input_cost + output_cost

    # Calculate the total cost for all API calls
    total_cost = total_cost_per_call * number_of_api_calls

    return total_cost

def _llm_json_object(user_prompt: str, system_prompt: str, model: str, provider: str):
    """
    Calls OpenAI API to perform aspect-based sentiment analysis (ABSA) on a given review text.

    Args:
        description (str): The review text to be analyzed.
        base_user_prompt (str): The user prompt to provide context for the LLM.
        base_system_prompt (str): The system prompt defining the extraction rules.
        openai_model_name (str): The OpenAI model name to be used for processing.

    Returns:
        str or dict: The structured JSON response from OpenAI, or an error message if an exception occurs.
    """
    try:
        if provider == "togetherai":
            from together import Together
            client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        else:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            response = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                logprobs=False,
            )
            return response.choices[0].message.content.strip()
    except Exception as e:
        return {"error": str(e)}


def extract_from_llm_output(llm_output):
    """
    Flatten LLM JSON output (string or dict) into a DataFrame with columns:
    theme, aspect, opinion, sentiment
    
    Handles:
    - LLM output as JSON string or dict
    - Themes with single object or list of objects
    """
    
    # If it's a string, try to convert to dict
    if isinstance(llm_output, str):
        try:
            llm_json = json.loads(llm_output)
        except json.JSONDecodeError as e:
            raise ValueError(f"Error parsing JSON: {e}\nLLM Output:\n{llm_output}")
    elif isinstance(llm_output, dict):
        llm_json = llm_output
    else:
        raise ValueError("LLM output must be a JSON string or a dictionary")
    
    rows = []
    
    for theme, value in llm_json.items():
        if isinstance(value, list):
            # multiple aspects for this theme
            for item in value:
                if all(k in item for k in ["aspect", "opinion", "sentiment"]):
                    rows.append({
                        "theme": theme,
                        "aspect": item["aspect"],
                        "opinion": item["opinion"],
                        "sentiment": item["sentiment"]
                    })
        elif isinstance(value, dict):
            # single aspect for this theme
            if all(k in value for k in ["aspect", "opinion", "sentiment"]):
                rows.append({
                    "theme": theme,
                    "aspect": value["aspect"],
                    "opinion": value["opinion"],
                    "sentiment": value["sentiment"]
                })
        else:
            # skip if value is not dict or list
            continue
    
    return pd.DataFrame(rows)

# Function to process one row
def process_row(row, user_prompt_template, system_prompt, model: str, provider: str):
    try:
        user_prompt_formatted = user_prompt_template.format(input=row['reviewtext'])
        llm_output = _llm_json_object(user_prompt_formatted, system_prompt, model=model, provider=provider)
        df_flat = extract_from_llm_output(llm_output)
        
        if df_flat.empty:
            return pd.DataFrame([{
                'productcode': row['productcode'],
                'reviewid': row['reviewid'],
                'reviewtext': row['reviewtext'],
                'llm_output': llm_output,   # included
                'theme': None,
                'aspect': None,
                'opinion': None,
                'sentiment': None
            }])
        else:
            # Add the original row info
            df_flat['productcode'] = row['productcode']
            df_flat['reviewid'] = row['reviewid']
            df_flat['reviewtext'] = row['reviewtext']
            df_flat['llm_output'] = llm_output   # <<< ADD THIS LINE
            return df_flat[['productcode', 'reviewid', 'reviewtext', 'llm_output', 'theme', 'aspect', 'opinion', 'sentiment']]
    
    except Exception as e:
        # In case of error, log it and return a row with None
        return pd.DataFrame([{
            'productcode': row['productcode'],
            'reviewid': row['reviewid'],
            'reviewtext': row['reviewtext'],
            'llm_output': None,
            'theme': None,
            'aspect': None,
            'opinion': None,
            'sentiment': None
        }])

# Multithreaded processing
def process_reviews_multithreaded(df, user_prompt_template, system_prompt, model: str, provider: str, max_workers=5):
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {executor.submit(process_row, row, user_prompt_template, system_prompt, model, provider): idx 
                           for idx, row in df.iterrows()}
        for future in as_completed(future_to_index):
            res_df = future.result()
            results.append(res_df)
    
    return pd.concat(results, ignore_index=True)

def run_step(
    input_data_path: str,
    output_dir: str,
    dataset_name: str,
    provider: str,
    model: str,
    sample_n: int | None = 100,
    sample_seed: int = 42,
    max_workers: int = 64,
    max_cost_usd: float = DEFAULT_MAX_DAILY_COST,
    cost_per_1m_input_tokens: float = DEFAULT_COST_PER_1M_INPUT_TOKENS,
    cost_per_1m_output_tokens: float = DEFAULT_COST_PER_1M_OUTPUT_TOKENS,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vi_reviews_data = pd.read_parquet(input_data_path)
    print("Size of input data {}".format(vi_reviews_data.shape))
    if sample_n is not None:
        vi_reviews_data = vi_reviews_data.sample(n=min(sample_n, len(vi_reviews_data)), random_state=sample_seed)

    # Read prompts
    with open(f'prompts/{dataset_name}/initial_theme_extraction/{dataset_name}_initial_theme_extraction_system_prompt.txt', 'r', encoding='utf-8') as f:
        system_prompt = f.read()
    with open(f'prompts/{dataset_name}/initial_theme_extraction/{dataset_name}_initial_theme_extraction_user_prompt.txt', 'r', encoding='utf-8') as f:
        user_prompt = f.read()

    # Optional cost estimate (OpenAI only)
    if provider == "openai":
        total_cost = calculate_openai_cost(
            system_prompt,
            user_prompt,
            output_tokens=200,
            input_tokens=60,
            model_name=model,
            cost_per_1m_input_tokens=cost_per_1m_input_tokens,
            cost_per_1m_output_tokens=cost_per_1m_output_tokens,
            number_of_api_calls=len(vi_reviews_data),
        )
        print(f"Estimated OpenAI cost: ${total_cost:.2f}")
        if total_cost > max_cost_usd:
            raise ValueError(f"Estimated cost {total_cost:.2f} exceeds max_cost_usd={max_cost_usd:.2f}")
        (out_dir / "cost_estimate.json").write_text(
            json.dumps({"estimated_cost_usd": total_cost}, indent=2),
            encoding="utf-8",
        )

    start = time.time()
    output_df = process_reviews_multithreaded(
        vi_reviews_data,
        user_prompt,
        system_prompt,
        model=model,
        provider=provider,
        max_workers=max_workers,
    )
    end = time.time()
    print("total time taken for LLM output: ", end - start)

    out_path = out_dir / f"{dataset_name}_initial_theme_extraction_output.parquet"
    output_df.to_parquet(out_path, index=False)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Initial theme extraction (local runner, no Valohai).")
    ap.add_argument("--input-data-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--datasetname", choices=["peersum", "space"], required=True)
    ap.add_argument("--provider", choices=["openai", "togetherai"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL_NAME)
    ap.add_argument("--sample-n", type=int, default=100, help="Sample N rows for quick runs; set 0 to disable sampling.")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--max-workers", type=int, default=64)
    ap.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_DAILY_COST)
    args = ap.parse_args()

    run_step(
        input_data_path=args.input_data_path,
        output_dir=args.output_dir,
        dataset_name=args.datasetname,
        provider=args.provider,
        model=args.model,
        sample_n=None if args.sample_n == 0 else args.sample_n,
        sample_seed=args.sample_seed,
        max_workers=args.max_workers,
        max_cost_usd=args.max_cost_usd,
    )