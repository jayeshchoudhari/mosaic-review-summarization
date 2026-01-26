import pandas as pd
import valohai
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import plotly.express as px
# from utils.project_utils import llm_model_call
import logging
import random
import os

from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()

product_summary_df = pd.read_parquet(valohai.inputs("product_summary_space").path())
print(f"Loaded step 1 data with {len(product_summary_df)} reviews")

space_golden_summary_df = pd.read_parquet(valohai.inputs("space_test_df").path())
print(f"Loaded step 1 data with {len(space_golden_summary_df)} reviews")

def extract_general_golden_summaries(
    space_golden_summary_df,
    product_col="productcode",
    gold_prefix="gold_summaries_",
    target_theme="general"
):
    """
    Extracts golden summaries for a specific theme (default: 'general')
    and returns them in long, exploded, versioned format.

    Output columns:
    [productcode, theme, version, golden_summary]
    """

    # 1️⃣ Identify gold summary columns
    gold_cols = [
        c for c in space_golden_summary_df.columns
        if c.startswith(gold_prefix)
    ]

    # 2️⃣ Melt into long format
    df = space_golden_summary_df.melt(
        id_vars=[product_col],
        value_vars=gold_cols,
        var_name="theme",
        value_name="golden_summary"
    )

    # 3️⃣ Clean theme names
    df["theme"] = df["theme"].str.replace(
        gold_prefix, "", regex=False
    )

    # 4️⃣ Explode list of summaries
    df = df.explode("golden_summary")

    # 5️⃣ Add version index (1, 2, 3, ...)
    df["version"] = (
        df.groupby([product_col, "theme"])
          .cumcount() + 1
    )

    # 6️⃣ Filter to target theme (e.g. 'general')
    df = df[df["theme"] == target_theme]

    # 7️⃣ Reorder columns
    df = df[[product_col, "theme", "version", "golden_summary"]]

    return df

def llm_model_call(system_prompt, user_prompt, model, provider="openai", max_retries=3):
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
        max_retries (int): Maximum number of retry attempts (default: 5)
        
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
#             response_format = {"type": "json_object"}
            response = client.chat.completions.create(
                model=model,
#                 response_format=response_format,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                logprobs=True,
#                 max_tokens=500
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

def fragments_to_yes_no(llm_response):
    """
    Convert LLM fragment extraction response to "yes" or "no".
    
    Args:
        llm_response (str): Raw LLM response with fragments or "No related fragments".
        
    Returns:
        str: "yes" if fragments found, "no" otherwise.
    """
    if not llm_response:
        return "no"
    
    # Check for common "no fragments" patterns
    llm_lower = llm_response.lower().strip()
    
    no_fragments_patterns = [
        "no related fragments",
        "no fragments",
        "none",
        "no relevant",
        "error:"
    ]
    
    for pattern in no_fragments_patterns:
        if pattern in llm_lower:
            return "no"
    
    # If there's substantial text content, assume fragments were found
    if len(llm_response.strip()) > 10:
        return "yes"
    
    return "no"


def extract_fragments_for_theme(product_summary, theme_name, system_prompts, user_prompt_template, model, provider):
    """
    Extract fragments for a single theme from the product summary.
    
    Args:
        product_summary (str): The product summary text.
        theme_name (str): Name of the theme to extract.
        system_prompts (dict): Dictionary of theme -> system prompt.
        user_prompt_template (str): User prompt template with {product_summary} placeholder.
        model (str): Model name.
        provider (str): Provider name.
        
    Returns:
        str: Raw LLM response with extracted fragments.
    """
    system_prompt = system_prompts[theme_name]
    user_prompt = user_prompt_template.format(product_summary=product_summary)
    
    _, raw_output, token_usage = llm_model_call(
        system_prompt,
        user_prompt,
        model=model,
        provider=provider,
        max_retries=3
    )
    
    if not raw_output:
        return "Error: LLM call failed"
    
    return raw_output

# --- Helper Function to Determine Column Names ---
def _standardize_row_keys(row):
    """
    Checks the presence of key columns and standardizes them.
    'version' is assigned a default if missing (needed for thread logging/merging).
    """
    standard_row = {
        'productcode': row.get('productcode'),
        # Determine the name of the summary column present in the row
        'summary_text': row.get('golden_summary', row.get('product_summary', '')),
        # Use existing version or default to 'v1' if working with a single summary row
        'version': row.get('version', 'v1'),
    }
    return standard_row

# --- Core Thread Processing Function ---
def process_row_thread(row, system_prompts, user_prompt_template, model, provider):
    """
    Process a single row: make 6 parallel LLM calls (one per theme), extract fragments, 
    convert to yes/no decisions.
    
    Args:
        row: Dictionary with productcode and summary (golden_summary or product_summary).
        system_prompts (dict): Dictionary mapping theme name to system prompt.
        user_prompt_template (str): User prompt template with {product_summary} placeholder.
        model (str): Model name.
        provider (str): Provider name.
        
    Returns:
        dict: {
            'productcode': str,
            'version': str,
            'product_summary': str,
            'yes_themes': list,
            'no_themes': list,
            'raw_output': dict  # theme -> fragments
        }
    """
    # Standardize keys to ensure access to 'summary_text' and 'version'
    standard_row = _standardize_row_keys(row)
    
    product_summary = standard_row['summary_text']
    productcode = standard_row['productcode']
    version = standard_row['version']
    
    # Extract fragments for all 6 themes in parallel
    raw_outputs = {}
    
    print("system prompts: ", system_prompts)
    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_theme = {
            executor.submit(
                extract_fragments_for_theme,
                product_summary,
                theme,
                system_prompts,
                user_prompt_template,
                model,
                provider
            ): theme
            for theme in SPACE_6_THEMES
        }
        
        for future in as_completed(future_to_theme):
            theme = future_to_theme[future]
            try:
                raw_output = future.result()
                print("raw_output: ", raw_output)
                raw_outputs[theme] = raw_output
            except Exception as e:
                print(f"⚠️  Error extracting {theme} for product {productcode}: {e}")
                raw_outputs[theme] = "Error: Exception occurred"
    
    # Convert fragments to yes/no
    theme_decisions = {
        theme: fragments_to_yes_no(raw_output)
        for theme, raw_output in raw_outputs.items()
    }
    
    # Build yes_themes and no_themes lists
    yes_themes = [theme for theme, decision in theme_decisions.items() if decision == "yes"]
    no_themes = [theme for theme, decision in theme_decisions.items() if decision == "no"]
    
    return {
        'productcode': productcode,
        'version': version,
        'product_summary': product_summary,
        'yes_themes': yes_themes,
        'no_themes': no_themes,
        'raw_output': raw_outputs  # Store as dict, will be converted to JSON string later
    }

# --- Threaded Runner Function ---
def run_llm_on_df_threaded(
    df, 
    system_prompts,  # Changed from single prompt to dict of prompts
    user_prompt_template, 
    model='gpt-4o-mini', 
    provider='openai', 
    max_workers=12  # Reduced default since we do 6 parallel calls per row
):
    """
    Runs LLM theme extraction in parallel using threads for all rows in a dataframe.
    Makes 6 parallel LLM calls per row (one per SPACE theme).
    Returns a new dataframe with structured outputs.
    
    Args:
        df: Input DataFrame with product summaries.
        system_prompts (dict): Dictionary mapping theme name to system prompt.
        user_prompt_template (str): User prompt template with {product_summary} placeholder.
        model (str): Model name to use.
        provider (str): Provider ('openai' or 'togetherai').
        max_workers (int): Number of parallel workers. Each worker processes one row (6 LLM calls).
        
    Returns:
        pd.DataFrame: DataFrame with columns [productcode, version, product_summary, 
                                             yes_themes, no_themes, raw_output]
    """
    # Convert DataFrame to list of dictionaries
    rows = df.to_dict(orient='records')
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_row = {
            executor.submit(process_row_thread, row, system_prompts, user_prompt_template, model, provider): row
            for row in rows
        }
        
        for future in as_completed(future_to_row):
            row = future_to_row[future]
            # Standardize keys here again for logging and error reporting
            standard_row = _standardize_row_keys(row)
            
            try:
                result = future.result()
                # Convert raw_output dict to JSON string for CSV storage
                if isinstance(result['raw_output'], dict):
                    result['raw_output'] = json.dumps(result['raw_output'], indent=2)
                results.append(result)
            except Exception as e:
                print(f"❌ Error processing product {standard_row['productcode']} version {standard_row['version']}: {e}")
                
                # Append standard empty structure on failure
                results.append({
                    'productcode': standard_row['productcode'],
                    'version': standard_row['version'],
                    'product_summary': standard_row['summary_text'],
                    'yes_themes': [],
                    'no_themes': [],
                    'raw_output': '{}'
                })

    final_df = pd.DataFrame(results)
    
    # Ensure final columns match the expected output order
    final_df = final_df[[
        'productcode', 
        'version', 
        'product_summary', 
        'yes_themes', 
        'no_themes',
        'raw_output'
    ]]
    
    return final_df

def compute_theme_count_percent(df, type_label="SPACE"):
    """
    Computes percentage distribution of yes_theme_count.

    Returns columns:
    [yes_theme_count, percent, type_summary]
    """

    theme_count_percent = (
        df["yes_theme_count"]
        .value_counts(normalize=True)
        .reset_index()
        .rename(columns={
            "index": "yes_theme_count",
            "proportion": "percent"   # <-- key fix
        })
    )

    theme_count_percent["percent"] *= 100
    theme_count_percent = theme_count_percent.sort_values("yes_theme_count")
    theme_count_percent["type_summary"] = type_label

    return theme_count_percent[["yes_theme_count", "percent", "type_summary"]]

golden_theme_summary_df = extract_general_golden_summaries(space_golden_summary_df)
print(golden_theme_summary_df.shape)

# Load theme identification prompts (6 system prompts + 1 shared user prompt)
SPACE_6_THEMES = ['Cleanliness', 'Rooms', 'Location', 'Staff & Service', 'Food', 'Building & Facilities']

THEME_PROMPT_FILES = {
    'Cleanliness': 'cleanliness_identification_prompt.txt',
    'Rooms': 'rooms_identification_prompt.txt',
    'Location': 'location_identification_prompt.txt',
    'Staff & Service': 'staff_and_service_identification_prompt.txt',
    'Food': 'food_identification_prompt.txt',
    'Building & Facilities': 'building_identification_prompt.txt'
}

# Load system prompts for each theme
system_prompts = {}
for theme_name, filename in THEME_PROMPT_FILES.items():
    prompt_path = f'prompts/space/theme_identification/{filename}'
    with open(prompt_path, 'r', encoding='utf-8') as f:
        system_prompts[theme_name] = f.read()

# Load shared user prompt template
with open('prompts/space/space_deep_dive/theme_identification_user_prompt.txt', 'r', encoding='utf-8') as f:
    user_prompt_template = f.read()

# Example usage
golden_summary_llm_output = run_llm_on_df_threaded(
    golden_theme_summary_df,
    system_prompts=system_prompts,  # Pass dict of 6 prompts
    user_prompt_template=user_prompt_template,
    model=config["product_summary_comparison_model"],
    provider=config["product_summary_comparison_provider"],
    max_workers=64  # Reduced from 64 since each row makes 6 parallel calls
)
print(golden_summary_llm_output.shape)
golden_summary_llm_output_save_path = valohai.outputs().path('golden_summary_llm_output.csv')
golden_summary_llm_output.to_csv(golden_summary_llm_output_save_path, index=False)

product_summary_llm_output = run_llm_on_df_threaded(
    product_summary_df,
    system_prompts=system_prompts,  # Pass dict of 6 prompts
    user_prompt_template=user_prompt_template,
    model=config["product_summary_comparison_model"],
    provider=config["product_summary_comparison_provider"],
    max_workers=64  # Reduced from 64 since each row makes 6 parallel calls
)
print(product_summary_llm_output.shape)
product_summary_llm_output_save_path = valohai.outputs().path('product_summary_llm_output.csv')
product_summary_llm_output.to_csv(product_summary_llm_output_save_path, index=False)

# Create a new column with the count of themes marked 'yes'
golden_summary_llm_output['yes_theme_count'] = golden_summary_llm_output['yes_themes'].apply(lambda x: len(x) if isinstance(x, list) else 0)
product_summary_llm_output['yes_theme_count'] = product_summary_llm_output['yes_themes'].apply(lambda x: len(x) if isinstance(x, list) else 0)

product_summary_llm_output = product_summary_llm_output[~(product_summary_llm_output['productcode']=='P19')]

theme_count_percent_gs = compute_theme_count_percent(
    golden_summary_llm_output,
    type_label="SPACE"
)

theme_count_percent_os = compute_theme_count_percent(
    product_summary_llm_output,
    type_label="Ours"
)

combined_df = pd.concat([theme_count_percent_os, theme_count_percent_gs])
combined_df_save_path = valohai.outputs().path('theme_coverage_distribution.csv')
combined_df.to_csv(combined_df_save_path, index=False)

combined_df['yes_theme_count_str'] = combined_df['yes_theme_count'].astype(str)

# Sort the data by the original numerical count for correct order
combined_df = combined_df.sort_values('yes_theme_count')

color_discrete_map = {
    "SPACE": "#EF553B",   # red
    "Ours": "#636EFA"    # blue
}
category_orders={
    "type_summary": ["Ours", "SPACE"],
    "yes_theme_count_str": [str(x) for x in sorted(combined_df["yes_theme_count"].unique())]
}

# Create grouped bar chart
fig2 = px.bar(
    combined_df,
    x='yes_theme_count_str', # Use the string/categorical version
    y='percent',
    color='type_summary',
    barmode='group',
#     text='percent',
    template='plotly_white', # Use a clean, professional white background
    color_discrete_map=color_discrete_map,
    category_orders=category_orders,
    labels={
        'yes_theme_count_str': 'Number of Themes Present in Summary', # Use the string column here
        'percent': 'Percentage of Products (%)',
        'type_summary': 'Dataset'
    },
#     title='Distribution of Theme Coverage Count Across Datasets'
)

# 1. Aesthetics: Format the text on bars (moved inside the plot area for neatness)
# fig2.update_traces(texttemplate='%{text:.1f}%', textposition='outside', cliponaxis=False)

# 2. X-Axis Fix: The axis is now categorical, so we just set padding.
fig2.update_xaxes(
    title='Number of Themes Covered',
    showgrid=False # Remove unnecessary grid lines for a cleaner look
)

# 3. Y-Axis Fix: Ensure the scale is clean and professional
fig2.update_yaxes(
    range=[0, 100], 
    showgrid=True, 
    gridcolor='#e0e0e0',
    ticks='outside'
)

fig2.update_layout(
    legend=dict(
        title = None,
        orientation="h",  # horizontal
        yanchor="bottom",
        y=1.02,           # slightly above the plot
        xanchor="center",
        x=0.5
    )
)

# 3. Y-Axis Fix: (Creates the left and right border)
fig2.update_yaxes(
    range=[0, 100], 
    showgrid=True, 
    gridcolor='#e0e0e0',
    ticks='outside',
    # --- ADDED FOR BORDER ---
    showline=True,
    linewidth=1,
    linecolor='black',
    mirror=True 
)

# 2. X-Axis Fix: (Creates the bottom and top border)
fig2.update_xaxes(
    title='Number of Themes Covered',
    showgrid=False,
    # --- ADDED FOR BORDER ---
    showline=True,
    linewidth=1,
    linecolor='black',
    mirror=True 
)

font_size = 20
font_size_axis = 24

fig2.update_layout(
    font=dict(size=font_size),
    legend=dict(font=dict(size=font_size_axis))
)

fig2.update_xaxes(
    title_font=dict(size=font_size_axis),
    tickfont=dict(size=font_size)
)

fig2.update_yaxes(
    title_font=dict(size=font_size_axis),
    tickfont=dict(size=font_size)
)

# White background
fig2.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white"
)

fig2.show()