import valohai
import pandas as pd
import logging

from utils import create_alias
from evaluators import calculate_rouge_f1, calculate_alignscore, calculate_theme_coverage, calculate_geval, calculate_theme_coverage_from_paper
from utils.push.vh_utils import get_config

dataset_name = valohai.parameters("datasetname").value
model_name = valohai.parameters("modelname").value

logging.info("Loading theme summary data...")
review_themes_data = pd.read_parquet(valohai.inputs("theme_summary_output").path())
print(review_themes_data.shape)

logging.info("Loading source review data...")
source_review_data = pd.read_parquet(valohai.inputs("data_all_reviews").path())
print(source_review_data.shape)

# Merge the two dataframes on productcode
merged_df = pd.merge(review_themes_data, source_review_data, on='productcode', how='inner')
print(merged_df.shape)

# Calculate the ROUGE-F1 score
rouge_f1_score = calculate_rouge_f1(merged_df, dataset_name)
print(f"ROUGE-F1 score: {rouge_f1_score}")