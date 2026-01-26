import valohai
from openai import OpenAI
from utils import create_alias
from utils.push.vh_utils import get_config
import os
import json
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import tiktoken

config = get_config()
openai_api_key = os.environ.get("OPENAI_API_KEY")
client = OpenAI(api_key=openai_api_key)
max_cost = config["max_daily_cost"]

dataset_name = valohai.parameters("datasetname").value
print(f"Dataset name: {dataset_name}")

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

def openai_model(user_prompt, system_prompt, openai_model_name):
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
        response = client.chat.completions.create(
            model=openai_model_name,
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
def process_row(row, user_prompt_template, system_prompt, openai_model_name):
    try:
        user_prompt_formatted = user_prompt_template.format(input=row['reviewtext'])
        llm_output = openai_model(user_prompt_formatted, system_prompt, openai_model_name)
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
def process_reviews_multithreaded(df, user_prompt_template, system_prompt, openai_model_name, max_workers=5):
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {executor.submit(process_row, row, user_prompt_template, system_prompt, openai_model_name): idx 
                           for idx, row in df.iterrows()}
        for future in as_completed(future_to_index):
            res_df = future.result()
            results.append(res_df)
    
    return pd.concat(results, ignore_index=True)

# read the parquet data
vi_reviews_data = pd.read_parquet(valohai.inputs("input_data").path())
print("Size of training Data {}".format(vi_reviews_data.shape))
vi_reviews_data = vi_reviews_data.sample(n=100, random_state=42)

# Read prompts
with open(f'prompts/{dataset_name}/initial_theme_extraction/{dataset_name}_initial_theme_extraction_system_prompt.txt', 'r', encoding='utf-8') as f:
    initial_theme_extraction_system_prompt = f.read()
with open(f'prompts/{dataset_name}/initial_theme_extraction/{dataset_name}_initial_theme_extraction_user_prompt.txt', 'r', encoding='utf-8') as f:
    initial_theme_extraction_user_prompt = f.read()

# calculate openAI cost before processing the data
total_cost = calculate_openai_cost(
    initial_theme_extraction_system_prompt,
    initial_theme_extraction_user_prompt,
    output_tokens=200,  # avg output tokens count
    input_tokens=60,  # avg review token count is ~52
    model_name=config["model_name"],
    cost_per_1m_input_tokens=config["cost_per_1m_input_tokens"],
    cost_per_1m_output_tokens=config["cost_per_1m_output_tokens"],
    number_of_api_calls=len(vi_reviews_data),
)
print(f"The total cost of using the OpenAI model is: ${total_cost:.2f}")

# anamoly check
assert (
    total_cost <= max_cost
), f"({total_cost}) is greater than {max_cost}"

# Log the total_cost using Valohai's logger
with valohai.logger() as logger:
    logger.log("total_cost", total_cost)

start = time.time()
# Example usage
output_df = process_reviews_multithreaded(
    vi_reviews_data,
    initial_theme_extraction_user_prompt,
    initial_theme_extraction_system_prompt,
    config["model_name"],
    max_workers=200
)
end = time.time()
print("total time taken for the OpenAI model output: ", end - start)

# saving training and inference data post data processing
llm_prompt_output_path = valohai.outputs().path(f"{dataset_name}_initial_theme_extraction_output.parquet")
output_df.to_parquet(llm_prompt_output_path)
create_alias(llm_prompt_output_path, f"{dataset_name}_initial_theme_extraction_output_current")