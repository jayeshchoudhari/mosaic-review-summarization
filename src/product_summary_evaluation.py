import valohai
import pandas as pd
import logging
import csv
from utils import create_alias
from evaluators import calculate_rouge_f1, calculate_alignscore, calculate_theme_coverage, calculate_geval, calculate_theme_coverage_from_paper
import nltk
nltk.download('punkt_tab')
from utils.push.vh_utils import get_config


logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("product_summary_evaluation.log"),
        logging.StreamHandler()
    ]
)

# Load configuration
config = get_config()

dataset_name = valohai.parameters("datasetname").value
model_name = valohai.parameters("modelname").value

logging.info("Loading product summary data...")
product_summary_df = pd.read_parquet(valohai.inputs("product_summary").path())
# product_summary_df = product_summary_df[product_summary_df['productcode']=='100585']
logging.info(f"Loaded {len(product_summary_df)} product summaries")

logging.info("Loading golden summary data...")
golden_summary_df = pd.read_parquet(valohai.inputs("golden_summary").path())
# golden_summary_df = golden_summary_df[golden_summary_df['productcode']=='100585']
logging.info(f"Loaded {len(golden_summary_df)} golden summaries")
if dataset_name == 'space':
    golden_summary_df = golden_summary_df[['productcode', 'gold_summaries_general']]
    golden_summary_df = golden_summary_df.rename(columns = {'gold_summaries_general' : 'golden_summary'})

######################################################
# Calculate ROUGE-F1 scores
######################################################
logging.info("\n" + "="*60)
logging.info("Starting ROUGE-F1 Evaluation")
logging.info("="*60)

rouge_results_df = calculate_rouge_f1(product_summary_df, golden_summary_df, dataset_name)

# Save detailed per-product ROUGE scores
rouge_detailed_path = valohai.outputs().path(f'rouge_scores_by_product_{model_name}_{dataset_name}.csv')
rouge_results_df.to_csv(rouge_detailed_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
create_alias(rouge_detailed_path, f'rouge_scores_by_product_{model_name}_{dataset_name}_current')
logging.info(f"Saved detailed ROUGE scores to: {rouge_detailed_path}")

# Aggregate by data_type (dev/test) and calculate mean for each metric
rouge_summary_df = rouge_results_df.groupby('data_type', as_index=False).agg({
    'rouge1_f1': 'mean',
    'rouge2_f1': 'mean',
    'rougel_f1': 'mean'
})

# Calculate final ROUGE-F1 as average of the three metric means per data_type
rouge_summary_df['mean_rouge_f1'] = (
    rouge_summary_df['rouge1_f1'] + 
    rouge_summary_df['rouge2_f1'] + 
    rouge_summary_df['rougel_f1']
) / 3.0

# Add product count per data_type
product_counts = rouge_results_df.groupby('data_type').size().reset_index(name='product_count')
rouge_summary_df = pd.merge(rouge_summary_df, product_counts, on='data_type')

# Save aggregated summary (2 rows: dev and test)
rouge_summary_path = valohai.outputs().path(f'rouge_summary_by_data_type_{model_name}_{dataset_name}.csv')
rouge_summary_df.to_csv(rouge_summary_path, index=False)
create_alias(rouge_summary_path, f'rouge_summary_by_data_type_{model_name}_{dataset_name}_current')
logging.info(f"Saved ROUGE summary by data_type to: {rouge_summary_path}")

######################################################
# AlignScore Evaluation
######################################################
# Calculate AlignScore-R and AlignScore-M
# logging.info("\n" + "="*60)
# logging.info("Starting AlignScore Evaluation")
# logging.info("="*60)

# # this is needed for fetching all source reviews at product level for alignscore-R evaluation
all_reviews_df = pd.read_parquet(valohai.inputs("data_all_reviews").path())

# # Directly groupby productcode and concatenate all sentences from all reviews
all_reviews_df = (
    all_reviews_df
    .groupby('productcode', as_index=False)
    .agg({'reviewtext': lambda x: " ".join(x)})
    .rename(columns={'reviewtext': 'all_source_reviews'})
)

checkpoint_path = valohai.inputs("model").path()
alignscore_results_df = calculate_alignscore(product_summary_df, golden_summary_df, all_reviews_df, checkpoint_path, dataset_name)

# Save detailed per-product AlignScore scores
alignscore_detailed_path = valohai.outputs().path(f'alignscore_scores_by_product_{model_name}_{dataset_name}.csv')
alignscore_results_df.to_csv(alignscore_detailed_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
create_alias(alignscore_detailed_path, f'alignscore_scores_by_product_{model_name}_{dataset_name}_current')
logging.info(f"Saved detailed AlignScore scores to: {alignscore_detailed_path}")

# Aggregate by data_type and merge with rouge_summary_df
alignscore_summary_df = alignscore_results_df.groupby('data_type', as_index=False).agg({
    'alignscore_r': 'mean',
    'alignscore_m': 'mean'
}).rename(columns={'alignscore_r': 'mean_alignscore_r', 'alignscore_m': 'mean_alignscore_m'})

# Merge with ROUGE summary
final_summary_df = pd.merge(rouge_summary_df, alignscore_summary_df, on='data_type', how='inner')

# Save combined summary (2 rows: dev and test with all metrics)
final_summary_path = valohai.outputs().path(f'evaluation_summary_by_data_type_{model_name}_{dataset_name}.csv')
final_summary_df.to_csv(final_summary_path, index=False)
create_alias(final_summary_path, f'evaluation_summary_by_data_type_{model_name}_{dataset_name}_current')
logging.info(f"Saved combined evaluation summary to: {final_summary_path}")

######################################################
# Theme Coverage Evaluation using LLM as a Judge
######################################################
logging.info("\n" + "="*60)
logging.info("Starting Theme Coverage Evaluation")
logging.info("="*60)

# Choose evaluation method based on config
# if config['top_6_theme_as_per_space_dataset']:
#     logging.info("Using paper-based theme identification method")
#     # Add dataset_name to config for evaluator
#     config_with_dataset = {**config, 'datasetname': dataset_name}
#     theme_coverage_results_df, theme_coverage_reasoning_df = calculate_theme_coverage_from_paper(product_summary_df, config_with_dataset)
# else:
#     logging.info("Using LLM-as-judge method (single LLM call)")
#     theme_coverage_results_df, theme_coverage_reasoning_df = calculate_theme_coverage(product_summary_df, config)

logging.info("Using paper-based theme identification method")
# Add dataset_name to config for evaluator
config_with_dataset = {**config, 'datasetname': dataset_name}
theme_coverage_results_df, theme_coverage_reasoning_df = calculate_theme_coverage_from_paper(product_summary_df, config_with_dataset)

# Save detailed per-product Theme Coverage scores
theme_coverage_detailed_path = valohai.outputs().path(f'theme_coverage_scores_by_product_{model_name}_{dataset_name}.csv')
theme_coverage_results_df.to_csv(theme_coverage_detailed_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
create_alias(theme_coverage_detailed_path, f'theme_coverage_scores_by_product_{model_name}_{dataset_name}_current')
logging.info(f"Saved detailed Theme Coverage scores to: {theme_coverage_detailed_path}")

# Save Theme Coverage reasoning/output
theme_coverage_reasoning_path = valohai.outputs().path('theme_coverage_reasoning.csv')
theme_coverage_reasoning_df.to_csv(theme_coverage_reasoning_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
logging.info(f"Saved Theme Coverage reasoning to: {theme_coverage_reasoning_path}")

# Aggregate by data_type
theme_coverage_summary_df = theme_coverage_results_df.groupby('data_type', as_index=False).agg({
    'theme_coverage_f1': 'mean',
    'theme_coverage_precision': 'mean',
    'theme_coverage_recall': 'mean'
}).rename(columns={
    'theme_coverage_f1': 'mean_theme_coverage_f1',
    'theme_coverage_precision': 'mean_theme_coverage_precision',
    'theme_coverage_recall': 'mean_theme_coverage_recall'
})

# Merge with existing summary (ROUGE + AlignScore)
final_summary_df = pd.merge(final_summary_df, theme_coverage_summary_df, on='data_type', how='inner')
# final_summary_df = pd.merge(rouge_summary_df, theme_coverage_summary_df, on='data_type', how='inner')

# Save updated combined summary (2 rows: dev and test with all metrics)
final_summary_path = valohai.outputs().path(f'evaluation_summary_by_data_type_{model_name}_{dataset_name}.csv')
final_summary_df.to_csv(final_summary_path, index=False)
create_alias(final_summary_path, f'evaluation_summary_by_data_type_{model_name}_{dataset_name}_current')
logging.info(f"Saved combined evaluation summary to: {final_summary_path}")

######################################################
# G-Eval Evaluation
######################################################
logging.info("\n" + "="*60)
logging.info("Starting G-Eval Evaluation")
logging.info("="*60)

geval_results_df = calculate_geval(product_summary_df, all_reviews_df, config, dataset_name)

# Save detailed per-product G-Eval scores
geval_detailed_path = valohai.outputs().path(f'geval_scores_by_product_{model_name}_{dataset_name}.csv')
geval_results_df.to_csv(geval_detailed_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
create_alias(geval_detailed_path, f'geval_scores_by_product_{model_name}_{dataset_name}_current')
logging.info(f"Saved detailed G-Eval scores to: {geval_detailed_path}")

# Aggregate by data_type
geval_summary_df = geval_results_df.groupby('data_type', as_index=False).agg({
    'geval_score': 'mean'
}).rename(columns={
    'geval_score': 'mean_geval_score'
})

# Merge with existing summary (ROUGE + AlignScore + Theme Coverage)
final_summary_df = pd.merge(final_summary_df, geval_summary_df, on='data_type', how='inner')

# Save updated combined summary (2 rows: dev and test with all metrics)
final_summary_path = valohai.outputs().path(f'evaluation_summary_by_data_type_{model_name}_{dataset_name}.csv')
final_summary_df.to_csv(final_summary_path, index=False)
create_alias(final_summary_path, f'evaluation_summary_by_data_type_{model_name}_{dataset_name}_current')
logging.info(f"Saved combined evaluation summary to: {final_summary_path}")