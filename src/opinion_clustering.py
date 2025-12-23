import valohai
import torch
import pandas as pd
import numpy as np
import csv
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import tiktoken
from utils import create_alias
from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()

# -------------------------
# 1. Function to get embeddings
# -------------------------
embed_model = SentenceTransformer('all-mpnet-base-v2')

def get_embeddings(texts, batch_size=1024):
    """
    Generate embeddings for a list of texts using the global SentenceTransformer model.
    
    Args:
        texts (list): List of text strings to generate embeddings for
        batch_size (int): Number of texts to process in each batch (default: 1024)
    
    Returns:
        numpy.ndarray: Array of normalized embeddings with shape (n_texts, embedding_dim)
    """
    embeddings = embed_model.encode(
        texts,
        show_progress_bar=False,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    return np.array(embeddings)

# -------------------------
# 2. MMR-based selection of multiple representatives
# -------------------------
def select_mmr_representatives(cluster_embeddings, cluster_opinions, num_representatives=3, diversity=0.5):
    """
    Select diverse representative opinions from a cluster using Maximal Marginal Relevance (MMR).
    Uses min-max normalization to ensure both relevance and diversity terms are on the same scale.
    
    Args:
        cluster_embeddings (numpy.ndarray): Embeddings of opinions in the cluster
        cluster_opinions (list): List of opinion texts in the cluster
        num_representatives (int): Number of representative opinions to select (default: 3)
        diversity (float): Balance between relevance and diversity (0.0-1.0, default: 0.5)
                          Higher values favor relevance, lower values favor diversity
    
    Returns:
        list: List of selected representative opinion texts
    """
    centroid = cluster_embeddings.mean(axis=0).reshape(1, -1)
    sim_to_centroid = cosine_similarity(cluster_embeddings, centroid)
    sim_between_opinions = cosine_similarity(cluster_embeddings)

    # Min-max normalization to ensure both terms are on the same scale
    def min_max_normalize(arr):
        """Normalize array to [0, 1] range using min-max scaling"""
        arr_min = arr.min()
        arr_max = arr.max()
        if arr_max == arr_min:  # Handle case where all values are the same
            return np.ones_like(arr) * 0.5
        return (arr - arr_min) / (arr_max - arr_min)
    
    # Normalize both similarity matrices to [0, 1] range
    sim_to_centroid_norm = min_max_normalize(sim_to_centroid.flatten()).reshape(-1, 1)
    sim_between_opinions_norm = min_max_normalize(sim_between_opinions.flatten()).reshape(sim_between_opinions.shape)

    selected_indices = []
    first_index = np.argmax(sim_to_centroid_norm)
    selected_indices.append(first_index)
    remaining_indices = [i for i in range(len(cluster_opinions)) if i != first_index]

    while len(selected_indices) < num_representatives and remaining_indices:
        best_score = -np.inf
        best_index = -1
        for index in remaining_indices:
            similarity_to_selected_norm = sim_between_opinions_norm[index, selected_indices].max()
            
            # MMR score with normalized terms
            score = diversity * sim_to_centroid_norm[index, 0] - (1 - diversity) * similarity_to_selected_norm
            if score > best_score:
                best_score = score
                best_index = index
        if best_index != -1:
            selected_indices.append(best_index)
            remaining_indices.remove(best_index)

    return [cluster_opinions[i] for i in selected_indices]

# -------------------------
# 3. Conditional clustering with HDBSCAN + MMR
# -------------------------
def cluster_opinions(opinions, min_cluster_size=5, min_samples=7, num_representatives=3, diversity=0.5, cluster_selection_epsilon=0.15):
    """
    Cluster opinions using HDBSCAN and select diverse representatives for each cluster.
    
    Args:
        opinions (list): List of opinion texts to cluster
        min_cluster_size (int): Minimum size for a cluster to be considered valid (default: 5)
        min_samples (int): Minimum number of samples in a neighborhood for core points (default: 7)
        num_representatives (int): Number of representative opinions to select per cluster (default: 3)
        diversity (float): Balance between relevance and diversity in MMR selection (default: 0.5)
        cluster_selection_epsilon (float): Distance threshold for cluster formation (default: 0.15)
    
    Returns:
        list: List of dictionaries containing cluster information with keys:
              'cluster_id', 'representatives', 'members'
    """
    if len(opinions) < min_cluster_size:
        return [{'cluster_id': None, 'representatives': None, 'members': opinions}]

    embeddings = get_embeddings(opinions)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        # HDBSCAN considers a point “core” if it has enough neighbors around it. min_samples sets how many neighbors are needed for a point to be considered dense enough to start forming a cluster.
        # large value -> clusters need more points to be valid; fewer clusters, only dense groups survive
        min_samples=min_samples,
        metric='euclidean',
        # Only points that are closer together than this threshold will form a distinct cluster
        cluster_selection_epsilon=cluster_selection_epsilon # Smaller epsilon → clusters must be very tight and highly similar; loose groups won’t form clusters.
    )
    labels = clusterer.fit_predict(embeddings)

    if len(set(labels)) <= 1:  # All noise or single cluster
        return [{'cluster_id': None, 'representatives': None, 'members': opinions}]

    cluster_results = []
    for cluster_id in set(labels):
        if cluster_id == -1:  # Noise
            continue
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_embeddings = embeddings[cluster_indices]
        members = [opinions[i] for i in cluster_indices]

        # Select multiple diverse representatives via MMR
        representatives = select_mmr_representatives(cluster_embeddings, members,
                                                     num_representatives=num_representatives,
                                                     diversity=diversity)

        cluster_results.append({
            'cluster_id': cluster_id,
            'representatives': representatives,
            'members': members
        })

    return cluster_results

# -------------------------
# 4. Apply to each (productcode, theme, sentiment)
# -------------------------
def map_opinions_to_clusters(df, min_cluster_size=5, min_samples=5, num_representatives=3, diversity=0.5, cluster_selection_epsilon=0.15, min_opinions_threshold=500):
    """
    Map opinions to clusters for each (productcode, theme, sentiment) group.
    Skips clustering for groups with fewer than min_opinions_threshold opinions.
    
    Args:
        df (pandas.DataFrame): DataFrame containing opinion data with columns:
                              productcode, theme, sentiment, opinion
        min_cluster_size (int): Minimum size for a cluster to be considered valid (default: 5)
        min_samples (int): Minimum number of samples in a neighborhood for core points (default: 5)
        num_representatives (int): Number of representative opinions to select per cluster (default: 3)
        diversity (float): Balance between relevance and diversity in MMR selection (default: 0.5)
        cluster_selection_epsilon (float): Distance threshold for cluster formation (default: 0.15)
        min_opinions_threshold (int): Minimum number of opinions required for clustering (default: 500)
    
    Returns:
        tuple: (cluster_details_df, opinion_mapping_df, clustering_stats_df)
               - cluster_details_df: DataFrame with cluster-level information
               - opinion_mapping_df: DataFrame with opinion-to-cluster mappings
               - clustering_stats_df: DataFrame with clustering statistics
    """
    summary_rows = []
    cluster_details_rows = []
    opinion_mapping_rows = []
    clustering_stats_rows = []  # New: track clustering statistics
    
    skipped_groups = 0
    processed_groups = 0

    for (product, theme, sentiment, data_type), group_df in tqdm(df.groupby(['productcode', 'theme', 'sentiment', 'data_type'])):
        opinions = group_df['opinion'].dropna().unique().tolist()
        
        # Check if we have enough opinions for clustering
        if len(opinions) < min_opinions_threshold:
            # Skip clustering, retain all opinions as-is
            skipped_groups += 1
            
            # Add to cluster details (single "cluster" with all opinions)
            cluster_details_rows.append({
                'productcode': product,
                'theme': theme,
                'sentiment': sentiment,
                'cluster_id': None,  # No clustering performed
                'representatives': None,  # No representatives when clustering is skipped
                'cluster_size': len(opinions),
                'cluster_members': opinions
            })
            
            # Add to opinion mapping (all opinions unclustered)
            for op in opinions:
                opinion_mapping_rows.append({
                    'productcode': product,
                    'data_type': data_type,
                    'theme': theme,
                    'sentiment': sentiment,
                    'opinion': op,
                    'cluster_id': None,  # No clustering
                    'representative_opinions': None  # No representatives when clustering is skipped
                })
        else:
            # Perform clustering for groups with sufficient opinions
            processed_groups += 1
            cluster_results = cluster_opinions(opinions,
                                               min_cluster_size=min_cluster_size,
                                               min_samples=min_samples,
                                               num_representatives=num_representatives,
                                               diversity=diversity,
                                               cluster_selection_epsilon=cluster_selection_epsilon)

            # Collect clustering statistics for this group
            valid_clusters = [c for c in cluster_results if c['cluster_id'] is not None]
            cluster_sizes = [len(c['members']) for c in valid_clusters]
            
            clustering_stats_rows.append({
                'productcode': product,
                'theme': theme,
                'count_of_clusters_formed': len(valid_clusters),
                'number_of_opinions_per_cluster': cluster_sizes,
                'min_samples': min_samples,
                'cluster_selection_epsilon': cluster_selection_epsilon
            })

            cluster_id_to_members = {}
            for c in cluster_results:
                cid = c['cluster_id']
                cluster_id_to_members[cid] = c['members']

                # Cluster-level details
                cluster_details_rows.append({
                    'productcode': product,
                    'theme': theme,
                    'sentiment': sentiment,
                    'cluster_id': cid,
                    'representatives': c['representatives'],
                    'cluster_size': len(c['members']),
                    'cluster_members': c['members']
                })

            # Opinion-level mapping
            for op in opinions:
                assigned_cluster = None
                representatives = None
                for cid, members in cluster_id_to_members.items():
                    if op in members:
                        assigned_cluster = cid
                        # Find representatives for that cluster
                        # Only set representatives if cluster_id is not None (valid cluster)
                        if cid is not None:
                            for c in cluster_results:
                                if c['cluster_id'] == cid:
                                    representatives = c['representatives']
                                    break
                        break

                opinion_mapping_rows.append({
                    'productcode': product,
                    'data_type': data_type,
                    'theme': theme,
                    'sentiment': sentiment,
                    'opinion': op,
                    'cluster_id': assigned_cluster,
                    'representative_opinions': representatives  # None if no valid clustering occurred
                })

    print(f"📈 Processed {processed_groups} groups with clustering, skipped {skipped_groups} groups (< {min_opinions_threshold} opinions)")

    cluster_details_df = pd.DataFrame(cluster_details_rows)
    opinion_mapping_df = pd.DataFrame(opinion_mapping_rows)
    clustering_stats_df = pd.DataFrame(clustering_stats_rows)

    return cluster_details_df, opinion_mapping_df, clustering_stats_df

def compress_opinions(opinion_mapping_df):
    """
    Replace clustered opinions with their representative opinions, while keeping unclustered ones as-is.
    Adds a flag column to indicate opinion source.
    
    Args:
        opinion_mapping_df (pandas.DataFrame): DataFrame containing opinion-to-cluster mappings
                                              with columns: productcode, data_type, theme, sentiment, opinion,
                                              cluster_id, representative_opinions
    
    Returns:
        pandas.DataFrame: DataFrame with compressed opinions containing columns:
                         productcode, data_type, theme, sentiment, opinion, opinion_source
    """

    # Step 1: Separate clustered vs unclustered opinions
    clustered_df = opinion_mapping_df.dropna(subset=['cluster_id']).copy()
    unclustered_df = opinion_mapping_df[opinion_mapping_df['cluster_id'].isna()].copy()

    # Step 2: For clustered rows, group by cluster_id and keep only the representative opinions once
    clustered_reps = (
        clustered_df
        .drop_duplicates(subset=['productcode', 'theme', 'sentiment', 'cluster_id'])
        .loc[:, ['productcode', 'data_type', 'theme', 'sentiment', 'cluster_id', 'representative_opinions']]
    )

    # Step 3: Flatten representative opinions (since it's a list)
    exploded_reps = (
        clustered_reps
        .explode('representative_opinions')
        .rename(columns={'representative_opinions': 'opinion'})
    )

    # Add flag for clustered opinions
    exploded_reps['opinion_source'] = 'cluster_representative'

    # Step 4: Prepare unclustered opinions and add flag
    unclustered_df = unclustered_df.loc[:, ['productcode', 'data_type', 'theme', 'sentiment', 'opinion']]
    unclustered_df['opinion_source'] = 'original'

    # Step 5: Concatenate both
    final_df = pd.concat([
        exploded_reps.loc[:, ['productcode', 'data_type', 'theme', 'sentiment', 'opinion', 'opinion_source']],
        unclustered_df.loc[:, ['productcode', 'data_type', 'theme', 'sentiment', 'opinion', 'opinion_source']]
    ], ignore_index=True)

    # Step 6: Remove duplicates just in case
    final_df = final_df.drop_duplicates().reset_index(drop=True)

    return final_df

review_themes_data = pd.read_parquet(valohai.inputs("theme_extraction_output").path())
print("Shape of input data", review_themes_data.shape)
review_themes_data = review_themes_data[~(review_themes_data['theme'].isin(['Other', '']))]
print("Shape of input data after removing Other and empty themes", review_themes_data.shape)

dataset_name = valohai.parameters("datasetname").value
model_name = valohai.parameters("modelname").value

# Group by ProductCode and theme to calculate sentiment statistics
sentiment_stats = review_themes_data.groupby(['productcode', 'theme']).agg({
    'sentiment': [
        lambda x: (x == 'positive').sum(),  # count_positive_opinions
        lambda x: (x == 'negative').sum(),  # count_negative_opinions
        lambda x: (x == 'neutral').sum(),  # count_negative_opinions
        lambda x: (x == 'positive').mean() * 100,  # pct_positive
        lambda x: (x == 'negative').mean() * 100   # pct_negative
    ],
    'opinion': 'count'  # unique_opinion_count
}).reset_index()

# Flatten column names
sentiment_stats.columns = ['productcode', 'theme', 'count_positive_opinions', 'count_negative_opinions', 'count_neutral_opinions', 'pct_positive', 'pct_negative', 'original_opinion_count']

# Merge the sentiment statistics back to the main dataframe
review_themes_data = pd.merge(review_themes_data, sentiment_stats, 
                                       on=['productcode', 'theme'], how='left')

review_themes_data = review_themes_data[['productcode', 'data_type', 'theme', 'opinion', 'sentiment', 'count_positive_opinions', 'count_negative_opinions', 'count_neutral_opinions', 'pct_positive', 'pct_negative', 'original_opinion_count']].drop_duplicates()

# Always save non-clustered version first
print("💾 Saving non-clustered version...")
opinions_df_no_cluster = review_themes_data.copy()
opinions_df_no_cluster['clustering_performed'] = False
opinions_df_no_cluster_path = valohai.outputs().path(f'opinion_clustering_no_cluster_{model_name}_{dataset_name}.parquet')
opinions_df_no_cluster.to_parquet(opinions_df_no_cluster_path, index=False)
create_alias(opinions_df_no_cluster_path, f'opinion_clustering_no_cluster_{model_name}_{dataset_name}_current')
print(f"✅ Saved non-clustered version: {opinions_df_no_cluster.shape}")

# Always perform clustering and save clustered version
print("🔄 Running opinion clustering...")
cluster_details_df, opinion_mapping_df, clustering_stats_df = map_opinions_to_clusters(
    review_themes_data, 
    config['min_cluster_size'], 
    config['min_samples'], 
    config['num_representatives'], 
    config['diversity'], 
    config['cluster_selection_epsilon'],
    config['min_opinions_threshold_for_clustering']
)

opinions_df_final = compress_opinions(opinion_mapping_df)

# Calculate sentiment statistics AFTER clustering at productcode × theme level
print("📊 Calculating sentiment statistics after clustering...")
sentiment_stats_after = opinions_df_final.groupby(['productcode', 'theme']).agg({
    'sentiment': [
        lambda x: (x == 'positive').sum(),  # count_positive_opinions_after
        lambda x: (x == 'negative').sum(),  # count_negative_opinions_after
        lambda x: (x == 'neutral').sum(),   # count_neutral_opinions_after
        lambda x: (x == 'positive').mean() * 100 if len(x) > 0 else 0,  # pct_positive_after
        lambda x: (x == 'negative').mean() * 100 if len(x) > 0 else 0   # pct_negative_after
    ],
    'opinion': 'count'  # unique_opinion_count_after
}).reset_index()

# Flatten column names
sentiment_stats_after.columns = [
    'productcode', 'theme',
    'count_positive_opinions_after', 
    'count_negative_opinions_after',
    'count_neutral_opinions_after',
    'pct_positive_after',
    'pct_negative_after',
    'unique_opinion_count_after'
]

# Merge sentiment statistics BEFORE clustering (from original data)
opinions_df_final = pd.merge(
    opinions_df_final,
    sentiment_stats,
    on=['productcode', 'theme'],
    how='left'
)

# Merge sentiment statistics AFTER clustering
opinions_df_final = pd.merge(
    opinions_df_final,
    sentiment_stats_after,
    on=['productcode', 'theme'],
    how='left'
)

# Rename columns to preserve before-clustering values and use after-clustering as current
opinions_df_final = opinions_df_final.rename(columns={
    # Preserve before-clustering values with suffix
    'count_positive_opinions': 'count_positive_opinions_before',
    'count_negative_opinions': 'count_negative_opinions_before',
    'count_neutral_opinions': 'count_neutral_opinions_before',
    'pct_positive': 'pct_positive_before',
    'pct_negative': 'pct_negative_before',
    'original_opinion_count': 'unique_opinion_count_before',
    # Use after-clustering values as current (for downstream code)
    'count_positive_opinions_after': 'count_positive_opinions',
    'count_negative_opinions_after': 'count_negative_opinions',
    'count_neutral_opinions_after': 'count_neutral_opinions',
    'pct_positive_after': 'pct_positive',
    'pct_negative_after': 'pct_negative',
    'unique_opinion_count_after': 'unique_opinion_count'
})

# Add original_opinion_count as alias for backward compatibility with theme_level_summary.py
opinions_df_final['original_opinion_count'] = opinions_df_final['unique_opinion_count_before']

print(opinions_df_final.shape)

# Add clustering_performed flag at productcode × theme × sentiment level
# Check which productcode × theme × sentiment groups had clustering performed
# A group had clustering if cluster_id is non-null for that specific sentiment group
clustering_flag_df = (
    opinion_mapping_df
    .groupby(['productcode', 'theme', 'sentiment'], as_index=False)
    .agg({
        'cluster_id': lambda x: x.notna().any()  # True if any cluster_id is non-null in this sentiment group
    })
    .rename(columns={'cluster_id': 'clustering_performed'})
)

# Merge the flag into opinions_df_final
opinions_df_final = pd.merge(
    opinions_df_final,
    clustering_flag_df,
    on=['productcode', 'theme', 'sentiment'],
    how='left'
)

# Fill any missing values with False (shouldn't happen, but safety check)
opinions_df_final['clustering_performed'] = opinions_df_final['clustering_performed'].fillna(False)

# Save all clustering-related outputs
print("💾 Saving clustered version and statistics...")
cluster_details_df = cluster_details_df[pd.notnull(cluster_details_df['cluster_id'])]

# Initialize tiktoken encoder for token counting
encoding = tiktoken.encoding_for_model('gpt-4')

# Helper function to count tokens for a Series of opinions
def count_tokens_for_opinions(opinions_series):
    """Count total tokens for a pandas Series of opinions"""
    if opinions_series is None or len(opinions_series) == 0:
        return 0
    total_tokens = 0
    for opinion in opinions_series:
        if pd.notna(opinion) and isinstance(opinion, str):
            total_tokens += len(encoding.encode(opinion))
    return total_tokens

# Calculate original unique opinion count and token count at productcode × theme × sentiment level
original_stats_df = (
    review_themes_data
    .groupby(['productcode', 'theme', 'sentiment'], as_index=False)
    .agg(
        original_unique_opinion_count=('opinion', 'count'),
        original_token_count=('opinion', lambda x: count_tokens_for_opinions(x))
    )
)

# Calculate token count after clustering at productcode × theme × sentiment level
after_clustering_stats_df = (
    opinions_df_final
    .groupby(['productcode', 'theme', 'sentiment'], as_index=False)
    .agg(
        unique_opinion_count_after_clustering=('opinion', 'count'),
        token_count_after_clustering=('opinion', lambda x: count_tokens_for_opinions(x))
    )
)

# Merge original and after-clustering stats
unique_opinion_diff_df = pd.merge(
    after_clustering_stats_df,
    original_stats_df,
    on=['productcode', 'theme', 'sentiment'],
    how='left'
)

# Fill any missing original counts with 0 (shouldn't happen, but safety check)
unique_opinion_diff_df['original_unique_opinion_count'] = unique_opinion_diff_df['original_unique_opinion_count'].fillna(0)
unique_opinion_diff_df['original_token_count'] = unique_opinion_diff_df['original_token_count'].fillna(0)

# Calculate the differences
unique_opinion_diff_df['unique_opinion_count_diff'] = (
    unique_opinion_diff_df['original_unique_opinion_count'] - 
    unique_opinion_diff_df['unique_opinion_count_after_clustering']
)
unique_opinion_diff_df['token_count_diff'] = (
    unique_opinion_diff_df['original_token_count'] - 
    unique_opinion_diff_df['token_count_after_clustering']
)

unique_opinion_diff_df_path_csv = valohai.outputs().path('unique_opinion_count_diff.csv')
unique_opinion_diff_df.to_csv(unique_opinion_diff_df_path_csv, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')

# Save all clustering outputs
cluster_details_df_path_csv = valohai.outputs().path('cluster_details.csv')
cluster_details_df.to_csv(cluster_details_df_path_csv, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')

cluster_details_df_path_parquet = valohai.outputs().path('cluster_details.parquet')
cluster_details_df.to_parquet(cluster_details_df_path_parquet, index=False)
create_alias(cluster_details_df_path_parquet, 'cluster_details_current')

opinion_mapping_df_path_csv = valohai.outputs().path('opinion_cluster_mapping.csv')
opinion_mapping_df.to_csv(opinion_mapping_df_path_csv, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')

opinion_mapping_df_path_parquet = valohai.outputs().path('opinion_cluster_mapping.parquet')
opinion_mapping_df.to_parquet(opinion_mapping_df_path_parquet, index=False)
create_alias(opinion_mapping_df_path_parquet, 'opinion_mapping_current')

# Save clustered version as separate file
# model_name = 'llama_3.1_70B'
opinions_df_with_cluster_path = valohai.outputs().path(f'opinion_clustering_with_cluster_{model_name}_{dataset_name}.parquet')
opinions_df_final.to_parquet(opinions_df_with_cluster_path, index=False)
alias_name = f"opinion_clustering_with_cluster_{model_name}_{dataset_name}_current"
create_alias(opinions_df_with_cluster_path, alias_name)
print(f"✅ Saved clustered version ({model_name}): {opinions_df_final.shape}")

# Handle clustering statistics
if len(clustering_stats_df) > 0:
    # Flatten all cluster sizes and calculate average
    all_cluster_sizes = [item for sublist in clustering_stats_df['number_of_opinions_per_cluster'] for item in sublist]
    avg_cluster_size = sum(all_cluster_sizes) / len(all_cluster_sizes) if all_cluster_sizes else 0
    
    clustering_stats_df = pd.DataFrame([{
        'count_of_clusters_formed': clustering_stats_df['count_of_clusters_formed'].sum(),
        'average_cluster_size': avg_cluster_size,
        'min_samples': clustering_stats_df['min_samples'].iloc[0],
        'cluster_selection_epsilon': clustering_stats_df['cluster_selection_epsilon'].iloc[0]
    }])
else:
    # Create empty DataFrame with correct columns if no clustering was performed
    clustering_stats_df = pd.DataFrame(columns=['count_of_clusters_formed', 'average_cluster_size', 'min_samples', 'cluster_selection_epsilon'])

# Save clustering statistics
clustering_stats_path_csv = valohai.outputs().path('clustering_statistics.csv')
clustering_stats_df.to_csv(clustering_stats_path_csv, index=False, quoting=csv.QUOTE_ALL, escapechar='\\')
create_alias(clustering_stats_path_csv, 'clustering_stats_current')