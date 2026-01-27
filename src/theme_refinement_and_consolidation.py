from sentence_transformers import SentenceTransformer, util
import torch
import pandas as pd
import argparse
from pathlib import Path

# frequency based filtering and semantic deduplication of themes is done here
def get_merged_themes(df, theme_col='theme', min_count=50, similarity_threshold=0.6, model_name='all-MiniLM-L6-v2'):
    """
    Deduplicate high-frequency themes and return only merged themes dictionary with logs.
    
    Args:
        df (pd.DataFrame): DataFrame with a 'theme' column.
        theme_col (str): Name of the theme column.
        min_count (int): Minimum frequency to consider a theme high-frequency.
        similarity_threshold (float): Cosine similarity threshold for merging.
        model_name (str): SentenceTransformer model name.
        
    Returns:
        dict: Mapping of kept themes to list of merged themes.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    df = df.copy()
    
    # Compute high-frequency themes
    theme_counts = df[theme_col].value_counts()
    high_freq_themes = theme_counts[theme_counts > min_count].index.tolist()
    high_freq_counts = theme_counts[high_freq_themes].values
    
    if not high_freq_themes:
        return {t: [] for t in theme_counts.index.tolist()}
    
    # Compute embeddings
    model = SentenceTransformer(model_name)
    embeddings = model.encode(high_freq_themes, convert_to_tensor=True, device=device)
    
    # Cosine similarity
    cosine_sim_matrix = util.cos_sim(embeddings, embeddings).cpu().numpy()
    
    # Deduplicate and track merged themes
    keep_indices = set(range(len(high_freq_themes)))
    merged_themes = {t: [] for t in high_freq_themes}
    
    for i in range(len(high_freq_themes)):
        for j in range(i + 1, len(high_freq_themes)):
            if j not in keep_indices:
                continue
            if cosine_sim_matrix[i, j] >= similarity_threshold:
                if high_freq_counts[i] >= high_freq_counts[j]:
                    keep_indices.discard(j)
                    merged_themes[high_freq_themes[i]].append(high_freq_themes[j])
                    print(f"Removed: '{high_freq_themes[j]}' | Kept: '{high_freq_themes[i]}' (sim={cosine_sim_matrix[i, j]:.2f})")
                else:
                    keep_indices.discard(i)
                    merged_themes[high_freq_themes[j]].append(high_freq_themes[i])
                    print(f"Removed: '{high_freq_themes[i]}' | Kept: '{high_freq_themes[j]}' (sim={cosine_sim_matrix[i, j]:.2f})")
                    break
    
    # Keep only the final themes
    final_merged_themes = {high_freq_themes[i]: merged_themes[high_freq_themes[i]] for i in keep_indices}
    
    return final_merged_themes

def get_theme_counts(df, theme_col='theme', merged_themes=None):
    """
    Generate DataFrame with finalised theme, original count, and updated count including merged similar themes.
    
    Args:
        df (pd.DataFrame): Original dataframe with theme column.
        theme_col (str): Column name containing themes.
        merged_themes (dict): Dictionary mapping final theme -> list of merged similar themes.
        
    Returns:
        pd.DataFrame: Columns = ['final_theme', 'original_count', 'updated_count']
    """
    if merged_themes is None:
        raise ValueError("merged_themes dict is required")
    
    # Original counts
    theme_counts = df[theme_col].value_counts()
    
    rows = []
    for final_theme, similar_list in merged_themes.items():
        # Original count of the kept theme
        orig_count = theme_counts.get(final_theme, 0)
        # Updated count = sum of counts of this theme + all merged similar themes
        updated_count = orig_count + sum(theme_counts.get(sim, 0) for sim in similar_list)
        rows.append({
            'final_theme': final_theme,
            'original_count': orig_count,
            'updated_count': updated_count
        })
    
    return pd.DataFrame(rows).sort_values(by='updated_count', ascending=False).reset_index(drop=True)

def run_step(
    initial_theme_output_path: str,
    output_dir: str,
    min_count: int = 100,
    similarity_threshold: float = 0.6,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    input_data = pd.read_parquet(initial_theme_output_path)
    print(f"Loaded step 1 data with {len(input_data)} rows")

    merged_themes = get_merged_themes(
        input_data,
        theme_col='theme',
        min_count=min_count,
        similarity_threshold=similarity_threshold,
        model_name=embedding_model,
    )

    df_theme_counts = get_theme_counts(input_data, merged_themes=merged_themes)
    out_csv = output_path / "theme_counts.csv"
    df_theme_counts.to_csv(out_csv, index=False)

    # Also save merged theme mapping for inspection/debugging
    (output_path / "merged_themes.json").write_text(
        pd.Series(merged_themes).to_json(force_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_csv


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Theme refinement and consolidation (local runner, no Valohai).")
    ap.add_argument("--initial-theme-output-path", required=True, help="Parquet from initial theme extraction.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--min-count", type=int, default=100)
    ap.add_argument("--similarity-threshold", type=float, default=0.6)
    ap.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    args = ap.parse_args()

    run_step(
        initial_theme_output_path=args.initial_theme_output_path,
        output_dir=args.output_dir,
        min_count=args.min_count,
        similarity_threshold=args.similarity_threshold,
        embedding_model=args.embedding_model,
    )