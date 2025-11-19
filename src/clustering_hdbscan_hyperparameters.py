import valohai
import torch
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
import logging
import gc

from utils import create_alias
from utils.push.vh_utils import get_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Get config
config = get_config()

# Load the sentence transformer model globally (shared across threads for GPU efficiency)
print("Loading SentenceTransformer model...")
embed_model = SentenceTransformer('all-mpnet-base-v2')
print("Model loaded successfully!")

def get_embeddings(texts, batch_size=128):
    """
    Generate embeddings for a list of texts using the global SentenceTransformer model.
    
    Args:
        texts (list): List of text strings to generate embeddings for
        batch_size (int): Number of texts to process in each batch (default: 128, reduced for memory efficiency)
    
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


def compute_cluster_cohesion(cluster_texts, embeddings=None):
    """
    Compute intra-cluster cohesion metrics for a list of text members.
    
    Args:
        cluster_texts (list[str] or np.ndarray): Sentences/reviews in a cluster.
        embeddings (np.ndarray, optional): Pre-computed embeddings. If None, will compute.
    
    Returns:
        dict with:
            - avg_pairwise_similarity
            - avg_distance_from_centroid
            - num_members
    """
    # Ensure it's a Python list
    if not isinstance(cluster_texts, list):
        cluster_texts = list(cluster_texts)

    if len(cluster_texts) < 2:
        return {
            'avg_pairwise_similarity': None,
            'avg_distance_from_centroid': None,
            'num_members': len(cluster_texts)
        }

    # Encode all sentences if not provided
    if embeddings is None:
        embeddings = embed_model.encode(
            cluster_texts, 
            convert_to_tensor=True, 
            normalize_embeddings=True,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
    else:
        # Convert to tensor if numpy array
        if isinstance(embeddings, np.ndarray):
            embeddings = torch.from_numpy(embeddings)
            if torch.cuda.is_available():
                embeddings = embeddings.cuda()

    # 1️⃣ Average pairwise similarity
    sim_matrix = util.cos_sim(embeddings, embeddings)
    n = len(cluster_texts)
    avg_pairwise_sim = (sim_matrix.sum() - n) / (n**2 - n)

    # 2️⃣ Average distance from centroid
    centroid = embeddings.mean(dim=0, keepdim=True)
    centroid_distances = 1 - util.cos_sim(embeddings, centroid)
    avg_centroid_dist = centroid_distances.mean().item()

    return {
        'avg_pairwise_similarity': avg_pairwise_sim.item(),
        'avg_distance_from_centroid': avg_centroid_dist,
        'num_members': n
    }


def cluster_opinions_with_hdbscan(opinions, min_cluster_size=5, min_samples=5, cluster_selection_epsilon=0.05):
    """
    Cluster opinions using HDBSCAN and return cluster assignments.
    
    Args:
        opinions (list): List of opinion texts
        min_cluster_size (int): Minimum size of clusters
        min_samples (int): Minimum samples parameter for HDBSCAN
        cluster_selection_epsilon (float): Cluster selection epsilon for HDBSCAN
    
    Returns:
        dict: Dictionary containing:
            - labels: Cluster labels for each opinion
            - embeddings: Embeddings for all opinions
            - n_clusters: Number of clusters formed
            - n_noise: Number of noise points
    """
    if len(opinions) < min_cluster_size:
        return {
            'labels': np.array([-1] * len(opinions)),
            'embeddings': get_embeddings(opinions),
            'n_clusters': 0,
            'n_noise': len(opinions)
        }

    embeddings = get_embeddings(opinions)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_epsilon=cluster_selection_epsilon
    )
    labels = clusterer.fit_predict(embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = np.sum(labels == -1)
    
    return {
        'labels': labels,
        'embeddings': embeddings,
        'n_clusters': n_clusters,
        'n_noise': n_noise
    }


def process_single_group(group_data):
    """
    Process a single product × theme × sentiment group with a single parameter combination.
    
    Args:
        group_data: Tuple of (product_code, theme, sentiment, opinions, min_samples, cluster_selection_epsilon)
    
    Returns:
        list: List of result dictionaries for the parameter combination
    """
    product_code, theme, sentiment, opinions, min_samples, cluster_selection_epsilon = group_data
    
    # Perform clustering
    cluster_result = cluster_opinions_with_hdbscan(
        opinions,
        min_cluster_size=5,  # Fixed as per requirement
        min_samples=min_samples,
        cluster_selection_epsilon=cluster_selection_epsilon
    )
    
    labels = cluster_result['labels']
    embeddings = cluster_result['embeddings']
    n_clusters = cluster_result['n_clusters']
    n_noise = cluster_result['n_noise']
    
    # Calculate metrics for each cluster
    cluster_ids = set(labels)
    cluster_ids.discard(-1)  # Remove noise label
    
    cluster_metrics = []
    for cluster_id in cluster_ids:
        cluster_mask = labels == cluster_id
        cluster_texts = [opinions[i] for i in range(len(opinions)) if cluster_mask[i]]
        cluster_embeddings = embeddings[cluster_mask]
        
        # Compute cohesion metrics
        cohesion = compute_cluster_cohesion(cluster_texts, cluster_embeddings)
        
        cluster_metrics.append({
            'ProductCode': product_code,
                    'theme': theme,
                    'sentiment': sentiment,
                'min_samples': min_samples,
            'cluster_selection_epsilon': cluster_selection_epsilon,
            'cluster_id': cluster_id,
            'cluster_size': len(cluster_texts),
            'avg_pairwise_similarity': cohesion['avg_pairwise_similarity'],
            'avg_distance_from_centroid': cohesion['avg_distance_from_centroid']
        })
        
        # Clean up cluster-specific variables
        del cluster_texts, cluster_embeddings, cohesion, cluster_mask
    
    # If no clusters formed, add a single row with None metrics
    if len(cluster_metrics) == 0:
        cluster_metrics.append({
            'ProductCode': product_code,
                    'theme': theme,
                    'sentiment': sentiment,
            'min_samples': min_samples,
            'cluster_selection_epsilon': cluster_selection_epsilon,
            'cluster_id': None,
            'cluster_size': 0,
            'avg_pairwise_similarity': None,
            'avg_distance_from_centroid': None
        })
    
    # Add group-level metrics to each cluster row
    for metric in cluster_metrics:
        metric['n_clusters'] = n_clusters
        metric['n_noise'] = n_noise
        metric['total_opinions'] = len(opinions)
        metric['pct_clustered'] = ((len(opinions) - n_noise) / len(opinions) * 100) if len(opinions) > 0 else 0
    
    # Aggressive memory cleanup
    del labels, embeddings, cluster_result, n_clusters, n_noise, cluster_ids
    
    # Clear GPU cache and run garbage collection
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    return cluster_metrics


def run_hyperparameter_tuning(df, min_samples_values, cluster_selection_epsilon_values, min_opinions_threshold=500, max_threads=1):
    """
    Run HDBSCAN hyperparameter tuning on all product × theme × sentiment groups.
    
    Args:
        df (pd.DataFrame): Input dataframe with opinion data
        min_samples_values (list): List of min_samples values to try
        cluster_selection_epsilon_values (list): List of cluster_selection_epsilon values to try
        min_opinions_threshold (int): Minimum opinions required for clustering
        max_threads (int): Maximum number of threads for parallel processing (default: 1 for memory safety)
    
    Returns:
        tuple: (cluster_level_df, aggregated_df)
    """
    # Generate all parameter combinations
    param_combinations = list(product(min_samples_values, cluster_selection_epsilon_values))
    print(f"Testing {len(param_combinations)} parameter combinations: {param_combinations}")
    
    # Prepare base groups for processing (without parameter combinations)
    base_groups = []
    skipped_groups = 0
    
    for (product_code, theme, sentiment), group in df.groupby(['ProductCode', 'theme', 'sentiment']):
        opinions = group['opinion'].dropna().unique().tolist()
        
        # Apply threshold filter
        if len(opinions) < min_opinions_threshold:
            skipped_groups += 1
            continue
        
        base_groups.append((product_code, theme, sentiment, opinions))
    
    print(f"Processing {len(base_groups)} groups (skipped {skipped_groups} groups with < {min_opinions_threshold} opinions)")
    print(f"Total tasks: {len(base_groups)} groups × {len(param_combinations)} param combos = {len(base_groups) * len(param_combinations)} tasks")
    
    # Process one parameter combination at a time
    all_results = []
    
    for idx, params in enumerate(param_combinations):
        min_samples, cluster_selection_epsilon = params
        print(f"\n{'='*80}")
        print(f"Processing parameter combination {idx+1}/{len(param_combinations)}: min_samples={min_samples}, epsilon={cluster_selection_epsilon}")
        print(f"{'='*80}")
        
        # Create task list for this parameter combination
        tasks = []
        for product_code, theme, sentiment, opinions in base_groups:
            tasks.append((product_code, theme, sentiment, opinions, min_samples, cluster_selection_epsilon))
        
        # Process all groups with this parameter combination
        num_threads = min(max_threads, len(tasks))
        
        if num_threads == 1:
            # Sequential processing (memory-safe)
            for task in tqdm(tasks, desc=f"  Groups (params {idx+1}/{len(param_combinations)})"):
                try:
                    results = process_single_group(task)
                    all_results.extend(results)
                except Exception as e:
                    logging.error(f"Error processing group {task[0]}, {task[1]}, {task[2]} with params {task[4]}, {task[5]}: {e}")
        else:
            # Parallel processing (faster but more memory)
            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                future_to_task = {executor.submit(process_single_group, task): task for task in tasks}
                
                for future in tqdm(as_completed(future_to_task), total=len(tasks), desc=f"  Groups (params {idx+1}/{len(param_combinations)})"):
                    try:
                        results = future.result()
                        all_results.extend(results)
                    except Exception as e:
                        task = future_to_task[future]
                        logging.error(f"Error processing group {task[0]}, {task[1]}, {task[2]} with params {task[4]}, {task[5]}: {e}")
        
        # Aggressive memory cleanup after each parameter combination
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  ✓ Completed parameter combination {idx+1}/{len(param_combinations)} - Memory cleaned")
    
    # Create cluster-level dataframe
    cluster_level_df = pd.DataFrame(all_results)
    
    # Create aggregated dataframe (mean across all clusters for each parameter combination)
    aggregated_df = cluster_level_df.groupby(['min_samples', 'cluster_selection_epsilon']).agg({
        'n_clusters': 'sum',  # Total clusters across all groups
        'n_noise': 'sum',  # Total noise points across all groups
        'total_opinions': 'sum',  # Total opinions processed
        'cluster_size': 'mean',  # Average cluster size
        'avg_pairwise_similarity': 'mean',  # Mean of avg pairwise similarity across all clusters
        'avg_distance_from_centroid': 'mean',  # Mean of avg distance from centroid across all clusters
        'pct_clustered': 'mean'  # Average percentage clustered across all groups
    }).reset_index()
    
    # Rename columns for clarity
    aggregated_df = aggregated_df.rename(columns={
        'n_clusters': 'total_clusters_formed',
        'n_noise': 'total_noise_points',
        'cluster_size': 'avg_cluster_size',
        'avg_pairwise_similarity': 'mean_avg_pairwise_similarity',
        'avg_distance_from_centroid': 'mean_avg_distance_from_centroid',
        'pct_clustered': 'avg_pct_clustered'
    })
    
    return cluster_level_df, aggregated_df


# Main execution
if __name__ == "__main__":
    print("=" * 80)
    print("HDBSCAN Hyperparameter Tuning")
    print("=" * 80)
    
    # Read input data
    review_themes_data = pd.read_parquet(valohai.inputs("processed_data").path())
    print(f"Shape of input data: {review_themes_data.shape}")
    # review_themes_data = review_themes_data[(review_themes_data['ProductCode']=='101659P4') & 
    #                    (review_themes_data['theme']=='Tour Guide or Instructors')]
    
    # Filter out null opinions
    if 'opinion' in review_themes_data.columns:
        original_shape = review_themes_data.shape
        review_themes_data = review_themes_data.dropna(subset=['opinion'])
        print(f"Shape after filtering null opinions: {review_themes_data.shape} (removed {original_shape[0] - review_themes_data.shape[0]} rows)")
    
    # Define parameter ranges
    min_samples_values = [3, 5, 10, 15]
    cluster_selection_epsilon_values = [0.0, 0.05, 0.1, 0.15, 0.2]
    
    # Get threshold from config
    min_opinions_threshold = config['min_opinions_threshold_for_clustering']
    
    print(f"\nHyperparameter ranges:")
    print(f"  - min_samples: {min_samples_values}")
    print(f"  - cluster_selection_epsilon: {cluster_selection_epsilon_values}")
    print(f"  - min_cluster_size: 5 (fixed)")
    print(f"  - min_opinions_threshold: {min_opinions_threshold}")
    
    # Run hyperparameter tuning
    cluster_level_df, aggregated_df = run_hyperparameter_tuning(
        review_themes_data,
        min_samples_values,
        cluster_selection_epsilon_values,
        min_opinions_threshold=min_opinions_threshold,
        max_threads=8
    )
    
    print(f"\nResults:")
    print(f"  - Cluster-level metrics: {cluster_level_df.shape}")
    print(f"  - Aggregated metrics: {aggregated_df.shape}")
    
    # Save cluster-level metrics
    cluster_level_path = valohai.outputs().path('hdbscan_cluster_level_metrics.csv')
    cluster_level_df.to_csv(cluster_level_path, index=False)
    create_alias(cluster_level_path, 'hdbscan_cluster_level_metrics_current')
    print(f"✓ Saved cluster-level metrics to: hdbscan_cluster_level_metrics.csv")
    
    # Save aggregated metrics
    aggregated_path = valohai.outputs().path('hdbscan_aggregated_metrics.csv')
    aggregated_df.to_csv(aggregated_path, index=False)
    create_alias(aggregated_path, 'hdbscan_aggregated_metrics_current')
    
    print(f"✓ Saved aggregated metrics to: hdbscan_aggregated_metrics.csv")
    print("Hyperparameter tuning completed successfully!")
