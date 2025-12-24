import valohai
import numpy as np
import pandas as pd
import logging
import csv
import json
import nltk
nltk.download('punkt_tab')
from evaluators import calculate_alignscore

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("theme_summary_vs_source_review_eval.log"),
        logging.StreamHandler()
    ]
)

def process_human_annotated_data_peersum(json_data_location):
#     with open("./public_datasets/peersum_gt/br_annotation_result_fragments.json") as f:
#         data = json.load(f)
    with open(json_data_location) as f:
        data = json.load(f)

    rows = []
    for sample_id, sample in data.items():
        # Meta-review categorization
        meta_cat = sample.get("meta_review_categorization", {})
        for facet, fragments in meta_cat.items():
            for fragment in fragments:
                rows.append({
                    "sample_id": sample_id,
                    "paper_id": sample.get("paper_id"),
                    "source": "meta_review",
                    "facet": facet,
                    "fragment": fragment
                })

        # Review categorizations
        reviews = sample.get("reviews", [])
        review_cats = sample.get("review_categorization", [])
        for i, review_cat in enumerate(review_cats):
            review_id = reviews[i].get("review_id") if i < len(reviews) else None
            for facet, fragments in review_cat.items():
                for fragment in fragments:
                    rows.append({
                        "sample_id": sample_id,
                        "paper_id": sample.get("paper_id"),
                        "source": "review",
                        "reviewid": review_id,
                        "facet": facet,
                        "fragment": fragment
                    })

    df = pd.DataFrame(rows)
    print(f"\nShape: {df.shape}")
    print(f"\nFacet distribution:\n{df['facet'].value_counts()}")
    
    return df

def transform(fragment, whole_text, vector):
    """
    Marks words in vector as 1 where fragment appears in whole_text.
    Uses WORD-level indexing (not character-level).
    """
    start = whole_text.find(fragment)
    while start >= 0:
        if start != -1:
            prefix = whole_text[:start].split()
            target = fragment.split()
            for i in range(len(prefix), len(prefix) + len(target)):
                if i < len(vector):
                    vector[i] = 1
            start = whole_text.find(fragment, start + len(fragment))
        else:
            break


def words_sharing(vector_a, vector_b):
    """
    Calculates smoothed precision, recall, F1 between two binary word vectors.
    """
    assert len(vector_a) == len(vector_b)
    sharing_count = sum(1 for a, b in zip(vector_a, vector_b) if a == b == 1)
    ones_a = sum(vector_a)
    ones_b = sum(vector_b)
    
    # Smoothed recall and precision (add 1 to avoid division by zero)
    r = (sharing_count + 1) / (ones_a + 1)  # Recall: how much of ground truth is covered
    p = (sharing_count + 1) / (ones_b + 1)  # Precision: how much of prediction is correct
    f = 2 * (r * p) / (r + p) if (r + p) > 0 else 0
    return r, p, f, sharing_count, ones_a, ones_b


def calculate_prf_for_reviews(model_df, ground_truth_df, review_text_df, verbose=True):
    """
    Calculate P/R/F1 for REVIEWS.
    
    Args:
        model_df: Your model output (productcode, reviewid, theme, opinion)
        ground_truth_df: ZE or BR ground truth (productcode, reviewid, theme, opinion)
        review_text_df: DataFrame with full review text (productcode, reviewid, reviewtext)
        verbose: If True, print detailed debug info
    
    Returns:
        - final_results: Dictionary of P/R/F1 scores per facet
        - debug_df: DataFrame with detailed per-product × per-facet data
        - theme_metrics_df: DataFrame with theme-level metrics per product
        - all_reviews_metrics_df: DataFrame with all_reviews metrics per product
    """
    facets = ["Novelty", "Soundness", "Clarity", "Advancement", "Compliance"]
    
    # Get shared productcodes across all three DataFrames
    shared_productcodes = set(model_df['productcode'].unique()) & \
                          set(ground_truth_df['productcode'].unique()) & \
                          set(review_text_df['productcode'].unique())
    
    print(f"Evaluating on {len(shared_productcodes)} shared products")
    
    # Initialize result collectors per facet
    results = {facet: {'recall': [], 'precision': [], 'f1': []} for facet in facets}
    results['all_reviews'] = {'recall': [], 'precision': [], 'f1': []}
    
    # Collect detailed debug data
    debug_data = []
    
    # NEW: Collect theme-level metrics per product
    theme_metrics_data = []
    
    # NEW: Collect all_reviews metrics per product
    all_reviews_metrics_data = []
    
    for productcode in shared_productcodes:
        # Get all reviews for this product from review_text_df
        product_reviews = review_text_df[review_text_df['productcode'] == productcode]
        
        # Get model and ground truth data for this product
        model_reviews = model_df[model_df['productcode'] == productcode]
        gt_reviews = ground_truth_df[ground_truth_df['productcode'] == productcode]
        
        # Collect signals across all reviews for this product
        facet_signals_model = {facet: [] for facet in facets}
        facet_signals_gt = {facet: [] for facet in facets}
        facet_fragments_model = {facet: [] for facet in facets}
        facet_fragments_gt = {facet: [] for facet in facets}
        all_reviews_signal_model = []
        all_reviews_signal_gt = []
        
        for _, review_row in product_reviews.iterrows():
            review_id = review_row['reviewid']
            review_content = review_row['reviewtext']
            words_review = review_content.split()
            
            # Initialize binary vectors for each facet
            for facet in facets:
                signal_model = [0] * len(words_review)
                signal_gt = [0] * len(words_review)
                
                # Model fragments for this review and facet
                model_fragments = model_reviews[
                    (model_reviews['reviewid'] == review_id) & 
                    (model_reviews['theme'] == facet)
                ]['opinion'].tolist()
                
                for fragment in model_fragments:
                    if pd.notna(fragment):
                        transform(str(fragment), review_content, signal_model)
                        facet_fragments_model[facet].append({
                            'reviewid': review_id,
                            'fragment': str(fragment)
                        })
                
                # Ground truth fragments for this review and facet
                gt_fragments = gt_reviews[
                    (gt_reviews['reviewid'] == review_id) & 
                    (gt_reviews['theme'] == facet)
                ]['opinion'].tolist()
                
                for fragment in gt_fragments:
                    if pd.notna(fragment):
                        transform(str(fragment), review_content, signal_gt)
                        facet_fragments_gt[facet].append({
                            'reviewid': review_id,
                            'fragment': str(fragment)
                        })
                
                # Extend the facet-level signals
                facet_signals_model[facet].extend(signal_model)
                facet_signals_gt[facet].extend(signal_gt)
            
            # For all_reviews, create a combined signal (any facet marked = 1)
            combined_model = [0] * len(words_review)
            combined_gt = [0] * len(words_review)
            
            for facet in facets:
                model_frags = model_reviews[
                    (model_reviews['reviewid'] == review_id) & 
                    (model_reviews['theme'] == facet)
                ]['opinion'].tolist()
                for fragment in model_frags:
                    if pd.notna(fragment):
                        transform(str(fragment), review_content, combined_model)
                
                gt_frags = gt_reviews[
                    (gt_reviews['reviewid'] == review_id) & 
                    (gt_reviews['theme'] == facet)
                ]['opinion'].tolist()
                for fragment in gt_frags:
                    if pd.notna(fragment):
                        transform(str(fragment), review_content, combined_gt)
            
            all_reviews_signal_model.extend(combined_model)
            all_reviews_signal_gt.extend(combined_gt)
        
        # Calculate P/R/F1 per facet for this product
        for facet in facets:
            if len(facet_signals_model[facet]) > 0:
                a = np.array(facet_signals_gt[facet])  # Ground truth
                b = np.array(facet_signals_model[facet])  # Model prediction
                r, p, f, overlap, gt_words, model_words = words_sharing(a, b)
                results[facet]['recall'].append(r)
                results[facet]['precision'].append(p)
                results[facet]['f1'].append(f)
                
                # Store debug data
                debug_data.append({
                    'productcode': productcode,
                    'facet': facet,
                    'gt_fragments': facet_fragments_gt[facet],
                    'model_fragments': facet_fragments_model[facet],
                    'gt_words_marked': int(gt_words),
                    'model_words_marked': int(model_words),
                    'overlap_words': int(overlap),
                    'total_words_in_reviews': len(facet_signals_gt[facet]),
                    'recall': r,
                    'precision': p,
                    'f1': f
                })
                
                # NEW: Store theme-level metrics
                theme_metrics_data.append({
                    'productcode': productcode,
                    'theme': facet,
                    'gt_fragments_count': len(facet_fragments_gt[facet]),
                    'model_fragments_count': len(facet_fragments_model[facet]),
                    'gt_words_marked': int(gt_words),
                    'model_words_marked': int(model_words),
                    'overlap_words': int(overlap),
                    'total_words_in_reviews': len(facet_signals_gt[facet]),
                    'recall': r,
                    'precision': p,
                    'f1': f
                })
        
        # Calculate for all reviews combined
        if len(all_reviews_signal_model) > 0:
            a = np.array(all_reviews_signal_gt)
            b = np.array(all_reviews_signal_model)
            r, p, f, overlap, gt_words, model_words = words_sharing(a, b)
            results['all_reviews']['recall'].append(r)
            results['all_reviews']['precision'].append(p)
            results['all_reviews']['f1'].append(f)
            
            # NEW: Store all_reviews metrics per product
            all_reviews_metrics_data.append({
                'productcode': productcode,
                'gt_words_marked': int(gt_words),
                'model_words_marked': int(model_words),
                'overlap_words': int(overlap),
                'total_words_in_reviews': len(all_reviews_signal_gt),
                'recall': r,
                'precision': p,
                'f1': f
            })
    
    # Print detailed debug info
    if verbose:
        print("\n" + "="*100)
        print("DETAILED RAW DATA PER PRODUCT × FACET")
        print("="*100)
        
        for entry in debug_data:
            print(f"\n{'─'*80}")
            print(f"Product: {entry['productcode']} | Facet: {entry['facet']}")
            print(f"{'─'*80}")
            
            print(f"\n  📌 GROUND TRUTH Fragments ({len(entry['gt_fragments'])} total):")
            if entry['gt_fragments']:
                for i, frag in enumerate(entry['gt_fragments'][:5]):
                    print(f"     [{i+1}] Review: {frag['reviewid']}")
                    print(f"         Fragment: \"{frag['fragment'][:100]}{'...' if len(frag['fragment']) > 100 else ''}\"")
                if len(entry['gt_fragments']) > 5:
                    print(f"     ... and {len(entry['gt_fragments']) - 5} more")
            else:
                print("     (none)")
            
            print(f"\n  🤖 MODEL Fragments ({len(entry['model_fragments'])} total):")
            if entry['model_fragments']:
                for i, frag in enumerate(entry['model_fragments'][:5]):
                    print(f"     [{i+1}] Review: {frag['reviewid']}")
                    print(f"         Fragment: \"{frag['fragment'][:100]}{'...' if len(frag['fragment']) > 100 else ''}\"")
                if len(entry['model_fragments']) > 5:
                    print(f"     ... and {len(entry['model_fragments']) - 5} more")
            else:
                print("     (none)")
            
            print(f"\n  📊 WORD-LEVEL STATISTICS:")
            print(f"     Total words across all reviews: {entry['total_words_in_reviews']}")
            print(f"     Ground truth words marked (1s): {entry['gt_words_marked']}")
            print(f"     Model words marked (1s):        {entry['model_words_marked']}")
            print(f"     Overlapping words (both = 1):   {entry['overlap_words']}")
            
            print(f"\n  📈 METRICS (with +1 smoothing):")
            print(f"     Recall    = ({entry['overlap_words']}+1) / ({entry['gt_words_marked']}+1) = {entry['recall']:.4f}")
            print(f"     Precision = ({entry['overlap_words']}+1) / ({entry['model_words_marked']}+1) = {entry['precision']:.4f}")
            print(f"     F1        = {entry['f1']:.4f}")
    
    # Average across all products
    final_results = {}
    for key in results:
        final_results[key] = {
            'recall': np.mean(results[key]['recall']) if results[key]['recall'] else 0,
            'precision': np.mean(results[key]['precision']) if results[key]['precision'] else 0,
            'f1': np.mean(results[key]['f1']) if results[key]['f1'] else 0
        }
    
    # Create DataFrames
    debug_df = pd.DataFrame(debug_data)
    theme_metrics_df = pd.DataFrame(theme_metrics_data)
    all_reviews_metrics_df = pd.DataFrame(all_reviews_metrics_data)
    
    return final_results, debug_df, theme_metrics_df, all_reviews_metrics_df

# print("\n" + "="*100)
# print("FINAL RESULTS - Model vs BR")
# print("="*100)
# for facet, scores in results_br.items():
#     print(f"{facet}: R={scores['recall']:.4f}, P={scores['precision']:.4f}, F1={scores['f1']:.4f}")

# # Average of both (as reported in the paper)
# print("\n" + "="*100)
# print("FINAL RESULTS - Average (Model vs ZE+BR)")
# print("="*100)
# for facet in results_ze:
#     avg_r = (results_ze[facet]['recall'] + results_br[facet]['recall']) / 2
#     avg_p = (results_ze[facet]['precision'] + results_br[facet]['precision']) / 2
#     avg_f1 = (results_ze[facet]['f1'] + results_br[facet]['f1']) / 2
#     print(f"{facet}: R={avg_r:.4f}, P={avg_p:.4f}, F1={avg_f1:.4f}")

# Get parameters
dataset_name = valohai.parameters("datasetname").value
model_name = valohai.parameters("modelname").value

# reading the human annotated data
df_br = process_human_annotated_data_peersum("prompts/peersum/annotated_datasets/br_annotation_result_fragments.json")
print(df_br.shape)
df_ze = process_human_annotated_data_peersum("prompts/peersum/annotated_datasets/ze_annotation_result_fragments.json")
print(df_ze.shape)

review_fragment_ze = df_ze[df_ze['source']=='review']
print(review_fragment_ze.shape)
review_fragment_br = df_br[df_br['source']=='review']
print(review_fragment_br.shape)

review_fragment_br = review_fragment_br[['paper_id', 'reviewid', 'facet', 'fragment']]
review_fragment_br = review_fragment_br.rename(columns = {'paper_id' : 'productcode',
                                                         'facet' : 'theme',
                                                         'fragment' : 'opinion'})
review_fragment_ze = review_fragment_ze[['paper_id', 'reviewid', 'facet', 'fragment']]
review_fragment_ze = review_fragment_ze.rename(columns = {'paper_id' : 'productcode',
                                                         'facet' : 'theme',
                                                         'fragment' : 'opinion'})


# Load theme summary data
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
# logging.info("\n" + "="*60)
# logging.info("Calculating AlignScore (Theme Summary vs Source Reviews)")
# logging.info("="*60)

# # Load AlignScore checkpoint
# checkpoint_path = valohai.inputs("model").path()
# logging.info(f"AlignScore checkpoint: {checkpoint_path}")

# # Import AlignScore evaluator
# from evaluators.alignscore import AlignScoreEvaluator

# # Initialize evaluator
# evaluator = AlignScoreEvaluator(
#     model_name="roberta-large",
#     checkpoint_path=checkpoint_path,
#     use_gpu=True,
#     batch_size=4,
#     evaluation_mode="nli_sp"
# )

# # Prepare data for AlignScore
# sources = []
# claims = []

# for idx, row in merged_df.iterrows():
#     all_source_reviews = row['all_source_reviews']
#     theme_summary = row['theme_summary']
    
#     # Handle None/null values
#     if pd.isna(all_source_reviews) or all_source_reviews is None:
#         all_source_reviews = ""
#     if pd.isna(theme_summary) or theme_summary is None:
#         theme_summary = ""
    
#     sources.append(all_source_reviews)
#     claims.append(theme_summary)

# # Compute AlignScore
# logging.info(f"Computing AlignScore for {len(sources)} theme summaries...")
# alignscore_scores = evaluator.compute_alignscore(sources, claims)

# # Add scores to dataframe
# merged_df['alignscore'] = alignscore_scores

# # Save detailed row-level scores
# logging.info("\n" + "="*60)
# logging.info("Saving Results")
# logging.info("="*60)

# detailed_path = valohai.outputs().path(f'alignscore_theme_vs_reviews_detailed_{model_name}_{dataset_name}.csv')
# merged_df.to_csv(detailed_path, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
# create_alias(detailed_path, f'alignscore_theme_vs_reviews_detailed_{model_name}_{dataset_name}_current')
# logging.info(f"✅ Saved detailed scores to: {detailed_path}")
# logging.info(f"   Rows: {len(merged_df)}")

# # Aggregate by data_type
# summary_df = merged_df.groupby('data_type', as_index=False).agg({
#     'alignscore': 'mean',
#     'productcode': 'nunique',
#     'theme': 'count'
# })
# summary_df = summary_df.rename(columns={
#     'alignscore': 'mean_alignscore',
#     'productcode': 'product_count',
#     'theme': 'theme_count'
# })

# # Save aggregated summary
# summary_path = valohai.outputs().path(f'alignscore_theme_vs_reviews_summary_{model_name}_{dataset_name}.csv')
# summary_df.to_csv(summary_path, index=False)
# create_alias(summary_path, f'alignscore_theme_vs_reviews_summary_{model_name}_{dataset_name}_current')
# logging.info(f"✅ Saved summary scores to: {summary_path}")


# ========== USAGE ==========
# Calculate P/R/F1 against ZE ground truth
print("=== Model vs ZE ===")
results_ze, debug_df_ze, theme_metrics_df_ze, all_reviews_metrics_df_ze = calculate_prf_for_reviews(
    theme_summary_df, review_fragment_ze, source_review_df, verbose=False
)

# Calculate P/R/F1 against BR ground truth
print("\n\n=== Model vs BR ===")
results_br, debug_df_br, theme_metrics_df_br, all_reviews_metrics_df_br = calculate_prf_for_reviews(
    theme_summary_df, review_fragment_br, source_review_df, verbose=False
)

results_ze_df = pd.DataFrame(results_ze).T.reset_index(drop=False).rename(columns = {'index' : 'theme'})
results_br_df = pd.DataFrame(results_br).T.reset_index(drop=False).rename(columns = {'index' : 'theme'})

# getting the average metrics for all reviews
facet = "all_reviews"

avg_metrics_df = pd.DataFrame([{
    "avg_recall": (results_ze[facet]["recall"] + results_br[facet]["recall"]) / 2,
    "avg_precision": (results_ze[facet]["precision"] + results_br[facet]["precision"]) / 2,
    "avg_f1": (results_ze[facet]["f1"] + results_br[facet]["f1"]) / 2
}])

# Save aggregated metrics at theme level and agg level for all reviews
metrics_ze_path = valohai.outputs().path(f'metrics_theme_vs_reviews_ze_{model_name}_{dataset_name}.csv')
results_ze_df.to_csv(metrics_ze_path, index=False)
logging.info(f"✅ Saved summary scores to: {summary_path}")

metrics_br_path = valohai.outputs().path(f'metrics_theme_vs_reviews_br_{model_name}_{dataset_name}.csv')
results_br_df.to_csv(metrics_br_path, index=False)
logging.info(f"✅ Saved summary scores to: {summary_path}")

metrics_avg_path = valohai.outputs().path(f'metrics_theme_vs_reviews_avg_{model_name}_{dataset_name}.csv')
avg_metrics_df.to_csv(metrics_avg_path, index=False)
logging.info(f"✅ Saved summary scores to: {summary_path}")