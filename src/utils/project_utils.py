import pandas as pd
import os
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from functools import partial
from enum import Enum
from typing import Dict, List, Union
from pydantic import BaseModel, Field, RootModel, field_validator, ConfigDict
from functools import partial

class Sentiment(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral = "neutral"

class Category(str, Enum):
    ROOMS = "Rooms"
    BATHROOM = "Bathroom"
    STAFF_AND_SERVICE = "Staff & Service"
    LOCATION = "Location"
    CLEANLINESS = "Cleanliness"
    FOOD = "Food"
    TRANSPORTATION = "Transportation"
    VALUE_FOR_MONEY = "Value for Money"
    BUILDING_AND_FACILITIES = "Building & Facilities"
    QUIETNESS = "Quietness"
    OTHER = "Other"

class AspectOpinion(BaseModel):
    model_config = ConfigDict(extra='forbid')  # This ensures additionalProperties: false
    aspect: str
    opinion: str
    sentiment: Sentiment

# SPACE Dataset: Hotel review analysis with 11 predefined categories
class SpaceReviewAnalysis(BaseModel):
    """
    Review analysis for SPACE dataset with 11 predefined hotel-related categories.
    Each category can have a single object, array of objects, or null.
    """
    model_config = {"extra": "forbid"}  # This ensures additionalProperties: false

    rooms: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Rooms")
    bathroom: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Bathroom")
    staff_and_service: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Staff & Service")
    location: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Location")
    cleanliness: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Cleanliness")
    food: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Food")
    transportation: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Transportation")
    value_for_money: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Value for Money")
    building_and_facilities: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Building & Facilities")
    quietness: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Quietness")
    other: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Other")

    @classmethod
    def model_json_schema_for_openai(cls):
        """
        Generate JSON schema for OpenAI structured outputs.
        OpenAI requires all properties to be in the 'required' array.
        """
        schema = cls.model_json_schema()
        
        # For OpenAI structured outputs, all properties must be required
        if 'properties' in schema:
            schema['required'] = list(schema['properties'].keys())
        
        return schema

# PeerSUM Dataset: Academic paper review analysis with 6 predefined themes
class PeerSUMReviewAnalysis(BaseModel):
    """
    Review analysis for PeerSUM dataset with 6 predefined academic review themes.
    Each theme can have a single object, array of objects, or null.
    """
    model_config = {"extra": "forbid"}  # This ensures additionalProperties: false

    advancement: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Advancement")
    novelty: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Novelty")
    clarity: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Clarity")
    compliance: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Compliance")
    soundness: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Soundness")
    other: Union[AspectOpinion, List[AspectOpinion], None] = Field(default=None, alias="Other")

    @classmethod
    def model_json_schema_for_openai(cls):
        """
        Generate JSON schema for OpenAI structured outputs.
        OpenAI requires all properties to be in the 'required' array.
        """
        schema = cls.model_json_schema()
        
        # For OpenAI structured outputs, all properties must be required
        if 'properties' in schema:
            schema['required'] = list(schema['properties'].keys())
        
        return schema

# Legacy alias for backward compatibility (defaults to SPACE)
ReviewAnalysis = SpaceReviewAnalysis

# OpenAI client will be initialized only when needed
_openai_client = None

def _get_openai_client():
    """Lazy initialization of OpenAI client"""
    global _openai_client
    if _openai_client is None:
        try:
            from openai import OpenAI
            _openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        except ImportError:
            raise ImportError("OpenAI package is required for model functions. Install with: pip install openai")
    return _openai_client

def llm_model_call_with_schema(system_prompt, user_prompt, model, provider, stage, call_step, dataset_name="space"):
    """
    LLM model call with retry logic and schema validation support.
    Supports both OpenAI (with Pydantic schema) and TogetherAI (with json_object).
    
    Args:
        system_prompt (str): System prompt for the model
        user_prompt (str): User prompt for the model
        model (str): Model name to use
        provider (str): Provider to use - "openai" or "togetherai"
        stage (str): Stage of processing - 'initial_model_run' or 'validation'
        call_step (str): Description of the call step for logging
        dataset_name (str): Dataset name - "space" or "peersum" (default: "space")
        
    Returns:
        tuple: (response, output_text, token_usage_dict)
    """
    # Import retry decorators only when needed
    try:
        from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
    except ImportError:
        raise ImportError("Tenacity package is required for retry logic. Install with: pip install tenacity")
    
    # Apply retry decorator dynamically
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=5),
        retry=retry_if_exception_type((Exception,))
    )
    def _make_llm_call():
        # Initialize client based on provider
        if provider == "togetherai":
            from together import Together
            import os
            client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
            # print(f"Using TogetherAI client with model: {model}")
            
            # TogetherAI only supports json_object, not json_schema
            response_format = {"type": "json_object"} if stage == 'initial_model_run' else None
        else:  # openai
            client = _get_openai_client()
            
            if stage == 'initial_model_run':
                # Select the appropriate schema based on dataset
                if dataset_name == "peersum" or dataset_name == "peersum_annotated":
                    schema_class = PeerSUMReviewAnalysis
                else:  # default to space
                    schema_class = SpaceReviewAnalysis
                
                # Models that support json_schema (Structured Outputs)
                if model != 'gpt-4o-2024-05-13':
                    response_format = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "review_analysis",
                            "schema": schema_class.model_json_schema_for_openai(),
                            "strict": True
                        }
                    }
                else:
                    # Fallback to json_object for older models (gpt-4o-2024-05-13, gpt-4o base, etc.)
                    response_format = {"type": "json_object"}
            else:
                response_format = None
        
        try:
            response = client.chat.completions.create(
                model=model,
                response_format=response_format,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                logprobs=False
                # max_tokens=500
            )
            # print("response: ", response)
            
            current_call_tokens = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "api_calls": 1,
                "cached_tokens": 0
            }
            
            # Cached tokens only available for OpenAI
            if provider == "openai":
                try:
                    if hasattr(response.usage, "prompt_tokens_details") and hasattr(response.usage.prompt_tokens_details, "cached_tokens"):
                        current_call_tokens["cached_tokens"] = response.usage.prompt_tokens_details.cached_tokens
                except AttributeError:
                    pass
            
            return response, response.choices[0].message.content.strip(), current_call_tokens
            
        except Exception as e:
            import traceback
            logging.error(f"{provider.upper()} API call failed: {type(e).__name__}: {e}")
            logging.error(f"API call parameters: model={model}, provider={provider}, stage={stage}")
            logging.error(f"Full traceback:\n{traceback.format_exc()}")
            raise
    
    # Call the inner function to execute the API call
    return _make_llm_call()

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
            # print(f"Using TogetherAI client with model: {model}")
        else:  # default to openai
            from openai import OpenAI
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            # print(f"Using OpenAI client with model: {model}")
        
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
            logprobs=False,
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
    
def is_valid_date(date_str):
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def today_minus_days(days_to_subtract):
    today = date.today()
    new_date = today - timedelta(days=days_to_subtract)
    new_date_string = new_date.strftime("%Y-%m-%d")
    return new_date_string


def parse_run_date(run_date):
    if run_date == "prior_day":
        return today_minus_days(1)
    elif run_date == "today":
        return today_minus_days(0)
    else:
        if is_valid_date(run_date):
            return run_date
        raise ValueError("If supplying a specific date, it must be a valid date in the format YYYY-MM-DD")


# Token counting function needs to be top-level for pickling
def count_tokens(text, model_name):
    if pd.isna(text):
        return 0
    try:
        import tiktoken
    except ImportError:
        raise ImportError("tiktoken package is required for token counting. Install with: pip install tiktoken")
    encoding = tiktoken.encoding_for_model(model_name)
    return len(encoding.encode(text))

# Multiprocessing wrapper
def average_token_count_parallel(df, text_column, model_name="gpt-4o-mini", num_workers=4):
    """
    Use multiprocessing to compute the average number of tokens across review texts.
    Args:
        df (pd.DataFrame): The DataFrame containing reviews.
        text_column (str): The column with review text.
        model_name (str): OpenAI model name (used for tiktoken).
        num_workers (int): Number of parallel workers.
    Returns:
        float: Average number of tokens per review.
    """
    texts = df[text_column].dropna().tolist()

    # Use partial to fix model_name so only text is passed to the function
    count_tokens_fn = partial(count_tokens, model_name=model_name)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(count_tokens_fn, texts))

    total_tokens = sum(results)
    return total_tokens / len(results) if results else 0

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