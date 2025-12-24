import valohai
import pandas as pd
import logging
import csv
import nltk
nltk.download('punkt_tab')

from utils import create_alias
from evaluators import calculate_alignscore
from utils.push.vh_utils import get_config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("theme_summary_vs_source_review_eval.log"),
        logging.StreamHandler()
    ]
)

# Get parameters
dataset_name = valohai.parameters("datasetname").value
model_name = valohai.parameters("modelname").value

logging.info("="*60)
logging.info("Theme Summary vs Source Review Evaluation - AlignScore")
logging.info("="*60)
logging.info(f"Dataset: {dataset_name}")
logging.info(f"Model: {model_name}")

# Load theme summary data
logging.info("\nLoading theme summary data...")
theme_summary_df = pd.read_parquet(valohai.inputs("theme_summary_output").path())
logging.info(f"Loaded {len(theme_summary_df)} theme summaries")
logging.info(f"Columns: {list(theme_summary_df.columns)}")

# Select required columns
theme_summary_df = theme_summary_df[['productcode', 'data_type', 'theme', 'theme_summary']]
logging.info(f"Shape after column selection: {theme_summary_df.shape}")
logging.info(f"Unique products: {theme_summary_df['productcode'].nunique()}")
logging.info(f"Unique themes: {theme_summary_df['theme'].nunique()}")

# Load source review data
logging.info("\nLoading source review data...")
source_review_df = pd.read_parquet(valohai.inputs("data_all_reviews").path())
logging.info(f"Loaded {len(source_review_df)} source reviews")
logging.info(f"Unique products in source reviews: {source_review_df['productcode'].nunique()}")

# Aggregate all reviews by productcode (concatenate all reviewtext)
logging.info("\nAggregating source reviews by productcode...")
all_reviews_df = (
    source_review_df
    .groupby('productcode', as_index=False)
    .agg({'reviewtext': lambda x: " ".join(x)})
    .rename(columns={'reviewtext': 'all_source_reviews'})
)
logging.info(f"Aggregated to {len(all_reviews_df)} products")

# Merge theme summaries with aggregated source reviews
logging.info("\nMerging theme summaries with source reviews...")
merged_df = pd.merge(
    theme_summary_df,
    all_reviews_df,
    on='productcode',
    how='inner'
)
logging.info(f"Merged dataframe shape: {merged_df.shape}")
logging.info(f"Products after merge: {merged_df['productcode'].nunique()}")
logging.info(f"Themes after merge: {merged_df['theme'].nunique()}")

# Calculate AlignScore
logging.info("\n" + "="*60)
logging.info("Calculating AlignScore (Theme Summary vs Source Reviews)")
logging.info("="*60)

# Load AlignScore checkpoint
checkpoint_path = valohai.inputs("model").path()
logging.info(f"AlignScore checkpoint: {checkpoint_path}")

# Import AlignScore evaluator
from evaluators.alignscore import AlignScoreEvaluator

# Initialize evaluator
evaluator = AlignScoreEvaluator(
    model_name="roberta-large",
    checkpoint_path=checkpoint_path,
    use_gpu=True,
    batch_size=4,
    evaluation_mode="nli_sp"
)

# Prepare data for AlignScore
sources = []
claims = []

for idx, row in merged_df.iterrows():
    all_source_reviews = row['all_source_reviews']
    theme_summary = row['theme_summary']
    
    # Handle None/null values
    if pd.isna(all_source_reviews) or all_source_reviews is None:
        all_source_reviews = ""
    if pd.isna(theme_summary) or theme_summary is None:
        theme_summary = ""
    
    sources.append(all_source_reviews)
    claims.append(theme_summary)

# Compute AlignScore
logging.info(f"Computing AlignScore for {len(sources)} theme summaries...")
alignscore_scores = evaluator.compute_alignscore(sources, claims)

# Add scores to dataframe
merged_df['alignscore'] = alignscore_scores

# Save detailed row-level scores
logging.info("\n" + "="*60)
logging.info("Saving Results")
logging.info("="*60)

detailed_path = valohai.outputs().path(f'alignscore_theme_vs_reviews_detailed_{model_name}_{dataset_name}.csv')
merged_df.to_csv(detailed_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
create_alias(detailed_path, f'alignscore_theme_vs_reviews_detailed_{model_name}_{dataset_name}_current')
logging.info(f"✅ Saved detailed scores to: {detailed_path}")
logging.info(f"   Rows: {len(merged_df)}")

# Aggregate by data_type
summary_df = merged_df.groupby('data_type', as_index=False).agg({
    'alignscore': 'mean',
    'productcode': 'nunique',
    'theme': 'count'
})
summary_df = summary_df.rename(columns={
    'alignscore': 'mean_alignscore',
    'productcode': 'product_count',
    'theme': 'theme_count'
})

# Save aggregated summary
summary_path = valohai.outputs().path(f'alignscore_theme_vs_reviews_summary_{model_name}_{dataset_name}.csv')
summary_df.to_csv(summary_path, index=False)
create_alias(summary_path, f'alignscore_theme_vs_reviews_summary_{model_name}_{dataset_name}_current')
logging.info(f"✅ Saved summary scores to: {summary_path}")

# Log summary statistics
logging.info("\n" + "="*60)
logging.info("AlignScore Summary Statistics")
logging.info("="*60)
for _, row in summary_df.iterrows():
    logging.info(f"  {row['data_type']}:")
    logging.info(f"    Mean AlignScore: {row['mean_alignscore']:.4f}")
    logging.info(f"    Products: {row['product_count']}")
    logging.info(f"    Theme summaries: {row['theme_count']}")

overall_mean = merged_df['alignscore'].mean()
logging.info(f"\n  Overall Mean AlignScore: {overall_mean:.4f}")
logging.info("="*60)

logging.info("\n✅ Evaluation complete!")