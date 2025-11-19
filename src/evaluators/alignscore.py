import pandas as pd
import logging
from typing import List, Dict, Any, Optional


class AlignScoreEvaluator:
    """
    A wrapper class for AlignScore that evaluates factual consistency between generated text and source text.

    This class handles compatibility issues with different versions of transformers and provides
    a simple interface for evaluating factual alignment between generated summaries and source texts.
    """

    def __init__(
        self,
        model_name: str = "roberta-large",
        checkpoint_path: Optional[str] = None,
        use_gpu: bool = True,
        batch_size: int = 32,
        evaluation_mode: str = "nli_sp",
    ):
        """
        Initialize the AlignScore evaluator and immediately load the model.

        Args:
            model_name: Base model name (default: "roberta-large")
            checkpoint_path: Path to AlignScore checkpoint file (optional)
            use_gpu: Whether to use GPU if available
            batch_size: Batch size for scoring
            evaluation_mode: Evaluation mode ("nli", "nli_sp", "sp")
        """
        # Setup logging
        self.logger = logging.getLogger(__name__)

        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.batch_size = batch_size
        self.evaluation_mode = evaluation_mode
        self.use_gpu = use_gpu
        self.device = None  # Will be set when torch is imported
        self.torch_device = None
        self.scorer = None

        # Immediately load the model instead of lazy loading
        try:
            self._load_model()
        except Exception as e:
            self.logger.error(f"Failed to load AlignScore model during initialization: {e}")
            raise

    def _load_model(self) -> None:
        """
        Load the AlignScore model with proper error handling for dependency issues.
        """
        try:
            # Import torch here to avoid module-level import issues
            import torch
            import numpy as np
            
            # Set device now that torch is available
            device_str = "cuda:0" if torch.cuda.is_available() and self.use_gpu else "cpu"
            self.device = device_str
            self.torch_device = torch.device(device_str)

            from alignscore import AlignScore

            self.logger.info(f"Loading AlignScore model ({self.model_name})...")
            self.scorer = AlignScore(
                model=self.model_name,
                batch_size=self.batch_size,
                device=self.device,
                ckpt_path=self.checkpoint_path,
                evaluation_mode=self.evaluation_mode,
            )
            self.logger.info("AlignScore model loaded successfully.")

        except ImportError as e:
            if "argparse_utils" in str(e):
                self.logger.error("PyTorch Lightning version incompatibility detected.")
                self.logger.error("Please install a compatible version: pip install pytorch-lightning==1.7.7")
                raise ImportError("AlignScore requires PyTorch Lightning 1.x. Please install version 1.7.7")
            elif "cannot import name 'AdamW' from 'transformers'" in str(e):
                self.logger.error("ImportError: AdamW not found in transformers package.")
                self.logger.error("This is usually caused by version incompatibility. Try:")
                self.logger.error("pip install transformers==4.41.0 alignscore")
                raise ImportError(
                    "AlignScore requires compatible transformers version. Please use transformers==4.41.0"
                )
            else:
                self.logger.error(f"Failed to import alignscore: {e}")
                raise

        except Exception as e:
            self.logger.error(f"Error loading AlignScore model: {e}")
            raise

    def compute_alignscore(self, sources: List[str], generations: List[str]) -> List[float]:
        """
        Compute AlignScore between source texts and generated texts.

        Args:
            sources: List of source texts/contexts
            generations: List of generated texts/claims to evaluate

        Returns:
            List of AlignScore values between 0 and 1
        """
        if len(sources) != len(generations):
            raise ValueError("Number of source texts and generated texts must be the same")

        # Model should already be loaded in __init__
        if self.scorer is None:
            raise RuntimeError("AlignScore model not loaded. Initialization failed.")

        try:
            # Import torch here to avoid module-level import issues
            import torch
            
            # If the batch is large, process in chunks for better memory management
            if len(sources) > self.batch_size:
                import math
                from tqdm import tqdm

                chunk_size = self.batch_size
                num_chunks = math.ceil(len(sources) / chunk_size)
                self.logger.info(f"Processing {len(sources)} examples in {num_chunks} chunks of size {chunk_size}")

                all_scores = []

                for i in tqdm(range(num_chunks), desc="Processing chunks"):
                    start_idx = i * chunk_size
                    end_idx = min(start_idx + chunk_size, len(sources))

                    chunk_sources = sources[start_idx:end_idx]
                    chunk_generations = generations[start_idx:end_idx]

                    # If using CUDA, clear cache between batches
                    if torch.cuda.is_available() and self.device.startswith("cuda"):
                        torch.cuda.empty_cache()

                    chunk_scores = self.scorer.score(contexts=chunk_sources, claims=chunk_generations)
                    all_scores.extend(chunk_scores)

                return all_scores
            else:
                # For smaller batches, process all at once
                scores = self.scorer.score(contexts=sources, claims=generations)
                return scores

        except Exception as e:
            self.logger.error(f"Error computing AlignScore: {e}")
            # Return zero scores on error as fallback
            return [0.0] * len(sources)


def calculate_alignscore(product_summary_df, space_golden_summary_df, space_all_reviews_df, checkpoint_path):
    """
    Calculate AlignScore-R and AlignScore-M for product summaries.
    
    - AlignScore-R: Factual consistency between product_summary and source reviews
    - AlignScore-M: Mean AlignScore between product_summary and 3 golden summary versions
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary
        space_golden_summary_df (pd.DataFrame): DataFrame with columns:
                                               productcode, golden_summary (dict with v1, v2, v3)
        space_all_reviews_df (pd.DataFrame): DataFrame with columns:
                                            productcode, all_source_reviews (concatenated source reviews)
        checkpoint_path (str): Path to AlignScore model checkpoint
    
    Returns:
        pd.DataFrame: DataFrame with columns:
                     productcode, data_type, alignscore_r, alignscore_m
    """
    
    # Validate productcode overlap
    # product_codes_summary = set(product_summary_df['productcode'].unique())
    # product_codes_golden = set(space_golden_summary_df['productcode'].unique())
    # product_codes_reviews = set(space_all_reviews_df['productcode'].unique())
    
    # if product_codes_summary != product_codes_golden or product_codes_summary != product_codes_reviews:
    #     missing_in_golden = product_codes_summary - product_codes_golden
    #     missing_in_summary = product_codes_golden - product_codes_summary
    #     missing_in_reviews = product_codes_summary - product_codes_reviews
    #     missing_reviews_in_summary = product_codes_reviews - product_codes_summary
        
    #     error_msg = []
    #     if missing_in_golden:
    #         error_msg.append(f"Product codes in summary but not in golden: {missing_in_golden}")
    #     if missing_in_summary:
    #         error_msg.append(f"Product codes in golden but not in summary: {missing_in_summary}")
    #     if missing_in_reviews:
    #         error_msg.append(f"Product codes in summary but not in reviews: {missing_in_reviews}")
    #     if missing_reviews_in_summary:
    #         error_msg.append(f"Product codes in reviews but not in summary: {missing_reviews_in_summary}")
        
    #     raise ValueError(
    #         f"Productcode mismatch between dataframes!\n"
    #         f"Summary has {len(product_codes_summary)} products, "
    #         f"Golden has {len(product_codes_golden)} products, "
    #         f"Reviews has {len(product_codes_reviews)} products.\n"
    #         + "\n".join(error_msg)
    #     )
    
    # print(f"✅ Productcode validation passed: {len(product_codes_summary)} products match perfectly")
    
    # Initialize AlignScore evaluator
    print(f"🔄 Loading AlignScore model from checkpoint: {checkpoint_path}")
    evaluator = AlignScoreEvaluator(
        model_name="roberta-large",
        checkpoint_path=checkpoint_path,
        use_gpu=True,
        batch_size=4,
        evaluation_mode="nli_sp"
    )
    
    # Merge dataframes on productcode
    merged_df = pd.merge(
        product_summary_df[['productcode', 'data_type', 'product_summary']],
        space_golden_summary_df[['productcode', 'golden_summary']],
        on='productcode',
        how='inner'
    )
    merged_df = pd.merge(
        merged_df,
        space_all_reviews_df[['productcode', 'all_source_reviews']],
        on='productcode',
        how='inner'
    )
    
    print(f"\n{'='*60}")
    print(f"📊 Computing AlignScore-R (Product Summary vs Source Reviews)")
    print(f"{'='*60}")
    
    # Prepare data for AlignScore-R
    sources_r = []
    claims_r = []
    
    for idx, row in merged_df.iterrows():
        all_source_reviews = row['all_source_reviews']
        product_summary = row['product_summary']
        
        # Handle None/null values
        if pd.isna(all_source_reviews) or all_source_reviews is None:
            all_source_reviews = ""
        if pd.isna(product_summary) or product_summary is None:
            product_summary = ""
        
        sources_r.append(all_source_reviews)
        claims_r.append(product_summary)
    
    # Compute AlignScore-R
    alignscore_r_scores = evaluator.compute_alignscore(sources_r, claims_r)
    
    print(f"\n{'='*60}")
    print(f"📊 Computing AlignScore-M (Product vs Golden Summaries)")
    print(f"{'='*60}")
    
    # Prepare data for AlignScore-M (need to compute 3 times for v1, v2, v3)
    alignscore_m_scores = []
    
    for idx, row in merged_df.iterrows():
        product_summary = row['product_summary']
        golden_summary_dict = row['golden_summary']
        
        # Handle None/null product summary
        if pd.isna(product_summary) or product_summary is None:
            alignscore_m_scores.append(0.0)
            continue
        
        # Compute AlignScore for each golden version
        version_scores = []
        
        for version in ['v1', 'v2', 'v3']:
            if version not in golden_summary_dict:
                continue
            
            golden_summary = golden_summary_dict[version]
            
            # Compute single score
            score = evaluator.compute_alignscore([golden_summary], [product_summary])[0]
            version_scores.append(score)
        
        # Take mean of the 3 golden versions
        mean_alignscore_m = sum(version_scores) / len(version_scores) if version_scores else 0.0
        alignscore_m_scores.append(mean_alignscore_m)
    
    # Construct results dataframe
    results = []
    for idx, row in merged_df.iterrows():
        results.append({
            'productcode': row['productcode'],
            'data_type': row['data_type'],
            'alignscore_r': alignscore_r_scores[idx],
            'alignscore_m': alignscore_m_scores[idx]
        })
    
    results_df = pd.DataFrame(results)
    
    print(f"\n📊 AlignScore Calculation Complete:")
    print(f"   Total products evaluated: {len(results_df)}")
    print(f"   Average AlignScore-R: {results_df['alignscore_r'].mean():.4f}")
    print(f"   Average AlignScore-M: {results_df['alignscore_m'].mean():.4f}")
    
    return results_df

