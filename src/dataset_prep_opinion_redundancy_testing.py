import pandas as pd
import valohai
import random
import numpy as np
import concurrent.futures
from tqdm import tqdm
from utils import create_alias
from sentence_transformers import SentenceTransformer, util
# from sentence_transformers import SentenceTransformer, util
# import torch
from utils.push.vh_utils import get_config
# Get config yaml as dictionary
config = get_config()


opinion_clustering = pd.read_parquet(valohai.inputs("opinion_clustering").path())
print(opinion_clustering.shape)
cluster_details = pd.read_parquet(valohai.inputs("cluster_details").path())
print(cluster_details.shape)
print(cluster_details[['ProductCode', 'theme']].drop_duplicates().shape)

# we need the rest of the opinions which are not part of any cluster
opinion_clustering_subset = opinion_clustering[opinion_clustering['opinion_source']!='cluster_representative']
# checking primary key
print(opinion_clustering_subset[['ProductCode', 'theme', 'sentiment', 'opinion']].drop_duplicates().shape)


# # Load globally (do this only once)
# model = SentenceTransformer('all-MiniLM-L6-v2')

# def compute_cluster_cohesion(cluster_texts):
#     """
#     Compute intra-cluster cohesion metrics for a list of text members.

#     Args:
#         cluster_texts (list[str] or np.ndarray): Sentences/reviews in a cluster.

#     Returns:
#         dict with:
#             - avg_pairwise_similarity
#             - avg_distance_from_centroid
#             - num_members
#     """
#     # Ensure it's a Python list
#     if not isinstance(cluster_texts, list):
#         cluster_texts = list(cluster_texts)

#     if len(cluster_texts) < 2:
#         return {
#             'avg_pairwise_similarity': None,
#             'avg_distance_from_centroid': None,
#             'num_members': len(cluster_texts)
#         }

#     # Encode all sentences
#     embeddings = model.encode(cluster_texts, convert_to_tensor=True, normalize_embeddings=True)

#     # 1️⃣ Average pairwise similarity
#     sim_matrix = util.cos_sim(embeddings, embeddings)
#     n = len(cluster_texts)
#     avg_pairwise_sim = (sim_matrix.sum() - n) / (n**2 - n)

#     # 2️⃣ Average distance from centroid
#     centroid = embeddings.mean(dim=0, keepdim=True)
#     centroid_distances = 1 - util.cos_sim(embeddings, centroid)
#     avg_centroid_dist = centroid_distances.mean().item()

#     return {
#         'avg_pairwise_similarity': avg_pairwise_sim.item(),
#         'avg_distance_from_centroid': avg_centroid_dist,
#         'num_members': n
#     }

# import pandas as pd
# from concurrent.futures import ThreadPoolExecutor, as_completed
# from tqdm import tqdm

# def compute_all_cluster_cohesion(cluster_details, max_workers=8):
#     """
#     Compute cohesion metrics for all clusters in the DataFrame.

#     Args:
#         cluster_details (pd.DataFrame): Must have ['ProductCode', 'theme', 'cluster_id', 'cluster_members']
#         max_workers (int): Number of threads for parallel execution.

#     Returns:
#         pd.DataFrame: with columns ['ProductCode', 'theme', 'cluster_id', 'avg_pairwise_similarity', 'avg_distance_from_centroid', 'num_members']
#     """

#     # Ensure required columns exist
#     required_cols = {'ProductCode', 'theme', 'cluster_id', 'cluster_members'}
#     if not required_cols.issubset(cluster_details.columns):
#         raise ValueError(f"Missing required columns: {required_cols - set(cluster_details.columns)}")

#     # Prepare groups
#     groups = cluster_details.groupby(['ProductCode', 'theme', 'cluster_id'])

#     results = []

#     def process_group(key, group):
#         product, theme, cluster_id = key
#         cluster_texts = group['cluster_members'].values[0]
#         metrics = compute_cluster_cohesion(cluster_texts)
#         metrics.update({
#             'ProductCode': product,
#             'theme': theme,
#             'cluster_id': cluster_id
#         })
#         return metrics

#     with ThreadPoolExecutor(max_workers=max_workers) as executor:
#         futures = {executor.submit(process_group, key, group): key for key, group in groups}

#         for future in tqdm(as_completed(futures), total=len(futures), desc="Computing cluster cohesion"):
#             try:
#                 results.append(future.result())
#             except Exception as e:
#                 key = futures[future]
#                 print(f"⚠️ Error processing group {key}: {e}")

#     # Convert to DataFrame
#     result_df = pd.DataFrame(results)
#     return result_df

# cluster_quality_df = compute_all_cluster_cohesion(cluster_details, max_workers=64)
cluster_quality_df = pd.read_csv(valohai.inputs("cluster_quality").path())
print(cluster_quality_df.shape)

# picking only those clusters where inter cluster distance is minimal
cluster_quality_df_final = cluster_quality_df[(cluster_quality_df['avg_distance_from_centroid']<=0.2) &
                                             (cluster_quality_df['avg_pairwise_similarity']>=0.7)]

# considering only those clusters that are of good quality
cluster_details_final = pd.merge(cluster_details, cluster_quality_df_final, on = ['ProductCode', 'theme', 'cluster_id'], how = 'inner')
print(cluster_details_final.shape)

# qc check
prod_theme_sentiment_combo = cluster_details_final[['ProductCode', 'theme', 'sentiment']].drop_duplicates()
print(prod_theme_sentiment_combo.shape)

# considering only those product x theme x sentiment combinations that correspond to the good quality clusters
opinion_clustering_subset = pd.merge(opinion_clustering_subset, prod_theme_sentiment_combo, on = ['ProductCode', 'theme', 'sentiment'], how = 'inner')
print(opinion_clustering_subset.shape)

# checking primary key
print(opinion_clustering_subset[['ProductCode', 'theme', 'sentiment']].drop_duplicates().shape)

# Randomly select 10 opinions per ProductCode x theme x sentiment
# opinion_clustering_sampled = opinion_clustering_subset.groupby(['ProductCode', 'theme', 'sentiment'], group_keys=False).apply(
#     lambda x: x.sample(n=min(config["select_n_opinions_unclustered"], len(x)), random_state=42)
# ).reset_index(drop=True)
# print(opinion_clustering_sampled.shape)


# -----------------------------
# Helper: MMR Selection
# -----------------------------
def mmr_selection(documents, embeddings, top_n=10, diversity=0.7):
    """
    Selects top_n diverse yet relevant items using Maximal Marginal Relevance (MMR).
    """
    if len(documents) <= top_n:
        return documents

    similarity = util.cos_sim(embeddings, embeddings)
    mean_sim = similarity.mean(dim=1)

    selected_indices = [int(np.argmax(mean_sim))]
    remaining_indices = set(range(len(documents))) - set(selected_indices)

    for _ in range(top_n - 1):
        remaining_scores = []
        for idx in remaining_indices:
            relevance = mean_sim[idx]
            diversity_term = max([similarity[idx][j] for j in selected_indices])
            mmr_score = (1 - diversity) * relevance - diversity * diversity_term
            remaining_scores.append((idx, mmr_score))
        next_idx = max(remaining_scores, key=lambda x: x[1])[0]
        selected_indices.append(next_idx)
        remaining_indices.remove(next_idx)

    return [documents[i] for i in selected_indices]

# -----------------------------
# Helper: Process One Group
# -----------------------------
def process_group(args):
    """
    Runs MMR selection for one (ProductCode, theme, sentiment) group.
    """
    key, group, model, text_col, n, diversity = args
    opinions = group[text_col].tolist()
    embeddings = model.encode(opinions, convert_to_tensor=True)
    selected_texts = mmr_selection(opinions, embeddings, top_n=n, diversity=diversity)
    sampled_group = group[group[text_col].isin(selected_texts)]
    return sampled_group

# -----------------------------
# Main: Parallel Sampling
# -----------------------------
def sample_diverse_opinions_parallel(
    df,
    text_col="opinion",
    group_cols=["ProductCode", "theme", "sentiment"],
    n=10,
    diversity=0.7,
    max_workers=8
):
    """
    Performs group-wise MMR sampling of diverse opinions using multithreading.
    """
    model = SentenceTransformer("all-MiniLM-L6-v2")

    grouped = list(df.groupby(group_cols))
    args_list = [(key, group, model, text_col, n, diversity) for key, group in grouped]

    sampled_groups = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_group, args) for args in args_list]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Sampling Groups"):
            try:
                sampled_groups.append(future.result())
            except Exception as e:
                print(f"⚠️ Error in group: {e}")

    sampled_df = pd.concat(sampled_groups).reset_index(drop=True)
    return sampled_df

opinion_clustering_sampled_using_mmr = sample_diverse_opinions_parallel(
    opinion_clustering_subset,
    text_col="opinion",
    group_cols=["ProductCode", "theme", "sentiment"],
    n=config["select_n_opinions_unclustered"],
    diversity=0.8,
    max_workers=64  # Adjust based on your CPU
)
opinion_clustering_sampled = opinion_clustering_sampled_using_mmr.copy()

# collate the opinions which weren't part of any cluster
opinion_clustering_sampled_grouped = opinion_clustering_sampled.groupby(['ProductCode', 'theme', 'sentiment'], as_index=False).agg({
    'opinion': list
})
print(opinion_clustering_sampled_grouped.shape)
opinion_clustering_sampled_grouped['opinion_count'] = opinion_clustering_sampled_grouped['opinion'].apply(len)

# randomly pick 1 opinion from each cluster at theme x prod x sentiment level (cluster_details_final) and then pick the rest (10-n) from 
# opinions (opinion_clustering_sampled_grouped) which weren't part of any cluster
def sample_10_opinions(prod, theme, sentiment):
    # Get clusters for this group
    clusters = cluster_details_final[
        (cluster_details_final['ProductCode'] == prod) &
        (cluster_details_final['theme'] == theme) &
        (cluster_details_final['sentiment'] == sentiment)
    ]

    sampled_opinions = []

    # 1 opinion per cluster
    for _, row in clusters.iterrows():
        cluster_members = row['cluster_members']
        # Convert to list if it's a np.ndarray
        if hasattr(cluster_members, 'tolist'):
            cluster_members = cluster_members.tolist()
        # Only sample if non-empty
        if len(cluster_members) > 0:
            sampled_opinions.append(random.choice(cluster_members))
    
#     print(sampled_opinions)
    # Calculate how many more to sample
    remaining = config["select_n_opinions_unclustered"] - len(sampled_opinions)

    if remaining > 0:
        # Get the pool of opinions from opinion_clustering_sampled_grouped
        pool = opinion_clustering_sampled_grouped[
            (opinion_clustering_sampled_grouped['ProductCode'] == prod) &
            (opinion_clustering_sampled_grouped['theme'] == theme) &
            (opinion_clustering_sampled_grouped['sentiment'] == sentiment)
        ]['opinion'].tolist()

        # Flatten the list of lists
        pool_flat = [op for sublist in pool for op in sublist]

        # Sample remaining opinions
        if len(pool_flat) > 0:
            sampled_opinions.extend(random.sample(pool_flat, min(remaining, len(pool_flat))))

    return sampled_opinions[:10]

# test_df = opinion_clustering_sampled_grouped[(opinion_clustering_sampled_grouped['ProductCode']=='101659P4') &
#                                             (opinion_clustering_sampled_grouped['theme']=='Tour Guide or Instructors')]
# Apply to all product x theme x sentiment combinations
group_keys = opinion_clustering_sampled_grouped.groupby(['ProductCode','theme','sentiment']).size().reset_index()[['ProductCode','theme','sentiment']]

final_samples = []

for _, row in group_keys.iterrows():
    prod, theme, sentiment = row['ProductCode'], row['theme'], row['sentiment']
#     print(prod, "-", theme, "-", sentiment)
    sampled_list = sample_10_opinions(prod, theme, sentiment)
    final_samples.append({
        'ProductCode': prod,
        'theme': theme,
        'sentiment': sentiment,
        'sampled_opinions': sampled_list
    })

# Convert to DataFrame
sampled_df = pd.DataFrame(final_samples)
sampled_df.drop(['sentiment'], axis = 1, inplace = True)
print("Unique opinions count: ", sampled_df['sampled_opinions'].apply(len).nunique())

def create_text_columns_with_count(opinions_list, duplicate_counts):
    """
    Helper: create text columns and duplicate dictionary for one duplicate_counts list.
    """
    # opinions_text_no_redundancy
    opinions_text_no_redundancy = '\n'.join(opinions_list)
    
    # opinions_text_with_redundancy
    duplicated_texts = [
        text for text, count in zip(opinions_list, duplicate_counts)
        for _ in range(count)
    ]
    opinions_text_with_redundancy = '\n'.join(duplicated_texts)
    
    # duplicate_dict
    duplicate_dict = {opinion: count for opinion, count in zip(opinions_list, duplicate_counts)}
    
    return opinions_text_no_redundancy, opinions_text_with_redundancy, duplicate_dict

def generate_duplicate_variations(df, opinions_col='sampled_opinions', duplicate_counts_list=[]):
    """
    For each row in df, generate text columns for multiple duplicate_counts variations.
    
    Args:
        df (pd.DataFrame): Input DataFrame containing the opinions column
        opinions_col (str): Name of the column containing list of opinions
        duplicate_counts_list (list of lists): Each sublist contains counts per opinion
    
    Returns:
        pd.DataFrame: Expanded DataFrame containing text variations for all duplicate_counts,
                      with a dataset number flag for each variation
    """
    all_rows = []
    
    for dataset_num, dup_counts in enumerate(duplicate_counts_list, start=1):
        temp_df = df.copy()
        temp_df[['opinions_text_no_redundancy', 
                 'opinions_text_with_redundancy', 
                 'opinion_dup_dict']] = temp_df[opinions_col].apply(
            lambda x: pd.Series(create_text_columns_with_count(x, dup_counts))
        )
        temp_df['opinion_dup_counts'] = [dup_counts] * len(temp_df)
        temp_df['dataset_number'] = dataset_num  # new flag
        all_rows.append(temp_df)
    
    # Combine all variations into a single DataFrame
    combined_df = pd.concat(all_rows, ignore_index=True)
    return combined_df

# collate the opinions and create the duplicate variations
sampled_df_with_redundancy = generate_duplicate_variations(sampled_df, 
                                            opinions_col='sampled_opinions', 
                                            duplicate_counts_list=config["duplicate_counts_list"])

print(sampled_df_with_redundancy.shape)

dataset_path_csv = valohai.outputs().path('dataset_for_redundancy_testing.csv')
sampled_df_with_redundancy.to_csv(dataset_path_csv, index=False)

dataset_path_parquet = valohai.outputs().path('dataset_for_redundancy_testing.parquet')
sampled_df_with_redundancy.to_parquet(dataset_path_parquet, index=False)
create_alias(dataset_path_parquet, 'dataset_for_redundancy_testing_current')