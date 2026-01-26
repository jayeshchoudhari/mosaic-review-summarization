import pandas as pd
import valohai
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import plotly.express as px
from utils.project_utils import llm_model_call

from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()

theme_summary = pd.read_parquet(valohai.inputs("product_theme_summary_space").path())
print(f"Loaded step 1 data with {len(theme_summary)} reviews")

space_golden_summary_df = pd.read_parquet(valohai.inputs("space_test_df").path())
print(f"Loaded step 1 data with {len(space_golden_summary_df)} reviews")

# filtering for 6 themes which are present in SPACE data set
theme_summary = theme_summary[theme_summary['theme'].isin(['Cleanliness', 'Location', 'Staff & Service',
       'Rooms', 'Food', 'Building & Facilities'])]
theme_summary['theme'] = theme_summary['theme'].map({
    'Cleanliness': 'cleanliness',
    'Building & Facilities': 'building',
        'Food': 'food',
        'Location': 'location',
    'Staff & Service': 'service',
    'Rooms': 'rooms',
})
print(theme_summary.shape)


def process_and_extract_golden_theme_summary(
    space_golden_summary_df,
    product_col="productcode",
    gold_prefix="gold_summaries_",
    exclude_themes=("general",)
):
    """
    Transforms wide golden summary columns into a long, exploded, versioned format.

    Returns a DataFrame with columns:
    [productcode, theme, version, golden_summary]
    """

    # 1️⃣ Identify gold summary columns
    gold_cols = [c for c in space_golden_summary_df.columns if c.startswith(gold_prefix)]

    # 2️⃣ Melt into long format
    golden_theme_summary_df = space_golden_summary_df.melt(
        id_vars=[product_col],
        value_vars=gold_cols,
        var_name="theme",
        value_name="golden_summary"
    )

    # 3️⃣ Clean theme names
    golden_theme_summary_df["theme"] = golden_theme_summary_df["theme"].str.replace(
        gold_prefix, "", regex=False
    )

    # 4️⃣ Explode list of summaries
    golden_theme_summary_df = golden_theme_summary_df.explode("golden_summary")

    # 5️⃣ Add version index (1, 2, 3, ...)
    golden_theme_summary_df["version"] = (
        golden_theme_summary_df
        .groupby([product_col, "theme"])
        .cumcount() + 1
    )

    # 6️⃣ Exclude unwanted themes
    if exclude_themes:
        golden_theme_summary_df = golden_theme_summary_df[
            ~golden_theme_summary_df["theme"].isin(exclude_themes)
        ]

    # 7️⃣ Reorder columns
    golden_theme_summary_df = golden_theme_summary_df[
        [product_col, "theme", "version", "golden_summary"]
    ]

    return golden_theme_summary_df

golden_theme_summary_df = process_and_extract_golden_theme_summary(space_golden_summary_df)
print(golden_theme_summary_df.shape)

# Read prompts
with open('prompts/space/space_deep_dive/space_product_summary_sentiment_score_system_prompt.txt', 'r', encoding='utf-8') as f:
    product_summary_comparison_system_prompt = f.read()
with open('prompts/space/space_deep_dive/space_product_summary_sentiment_score_user_prompt.txt', 'r', encoding='utf-8') as f:
    product_summary_comparison_user_prompt = f.read()

# this prod x theme talks about kitchen and not food - thus removing it from the analysis
golden_theme_summary_df = golden_theme_summary_df[~((golden_theme_summary_df['productcode']=='P19') &
                       (golden_theme_summary_df['theme']=='food'))]
print(golden_theme_summary_df.shape)

theme_summary_comparision_df = pd.merge(golden_theme_summary_df, theme_summary, 
                                        on= ['productcode', 'theme'], how = 'left')
print(theme_summary_comparision_df.shape)
theme_summary_comparision_df.head()


def extract_score_from_llm_output(text):
    """
    Extracts the integer value of 'score' from a JSON-like string.
    """
    try:
        data = json.loads(text)
        return data.get("score", None)
    except json.JSONDecodeError:
        return None

def process_row_score(row, system_prompt, user_prompt_template, model, provider, run_number=1):
    """
    Process a single row: call LLM, extract score, return structured data.
    Includes the run_number column for repeated runs.
    """
    # Determine which column to use for theme summary
    theme_summary = row.get('golden_summary') or row.get('theme_summary')
    user_prompt = user_prompt_template.format(theme_summary=theme_summary)

    _, raw_output, _ = llm_model_call(
        system_prompt,
        user_prompt,
        model=model,
        provider=provider
    )
    
    # Extract score from raw_output
    score = extract_score_from_llm_output(raw_output) if raw_output else None
    
    result = {
        'productcode': row['productcode'],
        'theme': row['theme'],
        'score': score,
        'run_number': run_number  # new column
    }

    # Include version if present in the row
    if 'version' in row:
        result['version'] = row['version']
    
    return result


def run_score_extraction(
    df, system_prompt, user_prompt_template, model, provider='openai', 
    max_workers=64, number_of_repeat_runs=1
):
    """
    Run LLM scoring on all rows in a dataframe using threads.
    Repeat the scoring number_of_repeat_runs times and include run_number column.
    Returns a new dataframe with productcode, theme, version (if present), score, and run_number.
    """
    all_results = []

    for run in range(1, number_of_repeat_runs + 1):
        rows = df.to_dict(orient='records')
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_row = {
                executor.submit(process_row_score, row, system_prompt, user_prompt_template, model, provider, run_number=run): row
                for row in rows
            }

            for future in as_completed(future_to_row):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    row = future_to_row[future]
                    logging.error(f"❌ Error processing product {row['productcode']} theme {row['theme']}: {e}")
                    fallback = {
                        'productcode': row['productcode'],
                        'theme': row['theme'],
                        'score': None,
                        'run_number': run
                    }
                    if 'version' in row:
                        fallback['version'] = row['version']
                    results.append(fallback)
        
        all_results.extend(results)

    final_df = pd.DataFrame(all_results)

    # Dynamically order columns: include 'version' only if it exists in the df
    columns_order = ['productcode', 'theme']
    if 'version' in df.columns:
        columns_order.append('version')
    columns_order += ['score', 'run_number']

    final_df = final_df[columns_order]
    return final_df


# Example usage
space_data_output = run_score_extraction(
    golden_theme_summary_df,
    system_prompt=product_summary_comparison_system_prompt,
    user_prompt_template=product_summary_comparison_user_prompt,
    model=config["theme_summary_comparison_model"],
    provider=config["theme_summary_comparison_provider"],
    max_workers=64,
    number_of_repeat_runs = 3
)
print(space_data_output.shape)


# Example usage
our_theme_summary_output = run_score_extraction(
    theme_summary,
    system_prompt=product_summary_comparison_system_prompt,
    user_prompt_template=product_summary_comparison_user_prompt,
    model=config["theme_summary_comparison_model"],
    provider=config["theme_summary_comparison_provider"],
    max_workers=64,
    number_of_repeat_runs=3
)

print(our_theme_summary_output.shape)
our_theme_summary_output.head()

def compute_space_score_distribution(
    df,
    score_col='score',
    bins=None,
    labels=None,
    type_label='SPACE'
):
    """
    Computes binned distribution (count + percentage) of sentiment scores.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing sentiment scores
    score_col : str
        Column name containing the score values
    bins : list
        Bin boundaries
    labels : list
        Labels for bins
    type_label : str
        Label to identify the source/type (e.g., SPACE)

    Returns
    -------
    pd.DataFrame
        DataFrame with score_bin, count, percent, and type
    """

    if bins is None:
        bins = [0, 20, 50, 80, 100]
    if labels is None:
        labels = ['<20', '20-50', '50-80', '>80']

    prod_summary_sentiment_score = df.groupby(['productcode', 'theme'], as_index=False).agg({'score' : 'mean'})
    print(prod_summary_sentiment_score.shape)
    df = prod_summary_sentiment_score.copy()

    # Bin the scores
    df['score_bin'] = pd.cut(
        df[score_col],
        bins=bins,
        labels=labels,
        right=False
    )

    # Count per bin
    score_counts = (
        df['score_bin']
        .value_counts()
        .sort_index()
        .reset_index()
    )
    score_counts.columns = ['score_bin', 'count']

    # Convert to percentage
    total = score_counts['count'].sum()
    score_counts['percent'] = (score_counts['count'] / total) * 100

    # Add type label
    score_counts['type'] = type_label

    return score_counts

space_score_counts = compute_space_score_distribution(
    space_data_output,
    score_col='score',
    type_label='SPACE'
)

our_score_counts = compute_space_score_distribution(
    our_theme_summary_output,
    score_col='score',
    type_label='Ours'
)

final_df = pd.concat([our_score_counts, space_score_counts])
final_df_save_path = valohai.outputs().path('sentiment_score_distribution.csv')
final_df.to_csv(final_df_save_path, index=False)

color_discrete_map = {
    "SPACE": "#EF553B",   # red
    "Ours": "#636EFA"    # blue
}
category_orders={"type_summary": ["Ours", "SPACE"]}

# Assuming your DataFrame is called score_counts
fig1 = px.bar(
    final_df,
    x='score_bin',
    y='percent',
    color='type',  # separate bars by 'type' column
    barmode='group',  # group bars side by side
#     text='percent',
    color_discrete_map = color_discrete_map,
    category_orders = category_orders,
    labels={'score_bin': 'Sentiment Score Range', 'percent': '% of Themes', 'type': 'Dataset'},
#     title='Distribution of Theme Scores'
)

font_size = 20
font_size_axis = 24

fig1.update_layout(
    font=dict(size=font_size),
    legend=dict(font=dict(size=font_size_axis))
)

fig1.update_xaxes(
    title_font=dict(size=font_size_axis),
    tickfont=dict(size=font_size)
)

fig1.update_yaxes(
    title_font=dict(size=font_size_axis),
    tickfont=dict(size=font_size)
)

# White background
fig1.update_layout(
    plot_bgcolor="white",
    paper_bgcolor="white"
)

# Set y-axis range to 0-100%
fig1.update_yaxes(range=[0, 100], showgrid=False, zeroline=False)
# Remove gridlines and axis lines
fig1.update_xaxes(showgrid=False, zeroline=False)

# Add a border around the plot area
fig1.update_xaxes(showline=True, linewidth=1, linecolor="black", mirror=True)
fig1.update_yaxes(showline=True, linewidth=1, linecolor="black", mirror=True)

# Optional: move legend to top
fig1.update_layout(
    legend=dict(
        title=None,
        orientation="h",
        yanchor="bottom",
        y=1.05,
        xanchor="center",
        x=0.5
    )
)

fig1.show()