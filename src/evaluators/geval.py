import pandas as pd
import numpy as np
import logging
import time
import re
from typing import Optional
from openai import OpenAI
import os


logger = logging.getLogger(__name__)


class GEvalEvaluator:
    """
    G-Eval evaluator for measuring faithfulness of product summaries to source reviews.
    Uses LLM to evaluate what percentage of opinions in the summary are supported by source reviews.
    """

    def __init__(self, model: str = "gpt-4o-mini", dataset_name: str = "space", max_retries: int = 3):
        """
        Initialize the G-Eval evaluator.

        Args:
            model (str): LLM model to use for G-Eval evaluation.
            dataset_name (str): Dataset name ('space' or 'peersum') to load appropriate prompts.
            max_retries (int): Maximum number of retries for parsing failures.
        """
        self.model = model
        self.dataset_name = dataset_name
        self.max_retries = max_retries
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"GEvalEvaluator initialized with model: {model}, dataset: {dataset_name}")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        
        # Load prompts
        self._load_prompts()

    def _load_prompts(self):
        """Load system and user prompts for G-Eval evaluation."""
        try:
            # Determine prompt directory based on dataset
            if self.dataset_name == 'space':
                prompt_base_path = 'prompts/space/evaluation'
            else:  # peersum
                prompt_base_path = 'prompts/peersum/evaluation'
            
            system_prompt_path = f'{prompt_base_path}/{self.dataset_name}_geval_system_prompt.txt'
            user_prompt_path = f'{prompt_base_path}/{self.dataset_name}_geval_user_prompt.txt'
            
            with open(system_prompt_path, 'r', encoding='utf-8') as f:
                self.system_prompt = f.read()
            with open(user_prompt_path, 'r', encoding='utf-8') as f:
                self.user_prompt_template = f.read()
            self.logger.info(f"G-Eval prompts loaded successfully for dataset: {self.dataset_name}")
        except Exception as e:
            self.logger.error(f"Failed to load G-Eval prompts for dataset {self.dataset_name}: {e}")
            self.system_prompt = None
            self.user_prompt_template = None

    def _call_llm_with_retry(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """
        Call LLM with retry mechanism for parsing failures.
        
        Args:
            system_prompt (str): System prompt for the LLM.
            user_prompt (str): User prompt for the LLM.
            
        Returns:
            Optional[str]: LLM response or None if all retries failed.
        """
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.0,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    logprobs=False
                )
                
                output = response.choices[0].message.content.strip()
                self.logger.debug(f"LLM response on attempt {attempt + 1}: {output}")
                return output
                        
            except Exception as e:
                self.logger.error(f"LLM call failed on attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
                    continue
                else:
                    self.logger.error("All retries failed for LLM call")
                    return None
        
        return None

    def _parse_score(self, llm_output: str) -> Optional[float]:
        """
        Parse the G-Eval score from LLM output.
        Expected format: A decimal number like "0.85" or "0.12"
        
        Args:
            llm_output (str): Raw LLM output
            
        Returns:
            Optional[float]: Parsed score between 0 and 1, or None if parsing failed
        """
        try:
            # Remove any whitespace
            llm_output = llm_output.strip()
            
            # Try to extract decimal number using regex
            # Look for patterns like: 0.85, .85, 0.8, etc.
            match = re.search(r'\b(\d*\.?\d+)\b', llm_output)
            
            if match:
                score = float(match.group(1))
                
                # Validate score is between 0 and 1
                if 0 <= score <= 1:
                    return score
                else:
                    self.logger.warning(f"Score {score} is outside valid range [0, 1]")
                    # If score is > 1, assume it's a percentage (e.g., 85 instead of 0.85)
                    if score > 1 and score <= 100:
                        return score / 100
                    return None
            else:
                self.logger.warning(f"Could not find decimal number in output: {llm_output}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error parsing G-Eval score: {e}")
            return None

    def evaluate_single(self, source_documents: str, generation_summary: str) -> Optional[float]:
        """
        Evaluate G-Eval score for a single product summary.

        Args:
            source_documents (str): Concatenated source review documents.
            generation_summary (str): The product-level summary text.

        Returns:
            Optional[float]: G-Eval score (0-1) or None if evaluation failed.
        """
        try:
            if not source_documents or not generation_summary:
                self.logger.warning("Empty source documents or generation summary")
                return 0.0

            if not self.system_prompt or not self.user_prompt_template:
                self.logger.error("Failed to load prompts for G-Eval evaluation")
                return None

            # Format user prompt
            user_prompt = self.user_prompt_template.format(
                source_documents=source_documents,
                generation_summary=generation_summary
            )

            # Call LLM with retry mechanism
            llm_output = self._call_llm_with_retry(self.system_prompt, user_prompt)
            if not llm_output:
                self.logger.error("Failed to get valid LLM response after all retries")
                return None

            # Parse score with retry logic
            score = None
            for attempt in range(self.max_retries):
                score = self._parse_score(llm_output)
                if score is not None:
                    self.logger.info(f"G-Eval score parsed successfully: {score:.4f}")
                    return score
                else:
                    self.logger.warning(f"Failed to parse score on attempt {attempt + 1}, retrying LLM call...")
                    if attempt < self.max_retries - 1:
                        # Retry with a more explicit prompt
                        user_prompt_retry = user_prompt + "\n\nIMPORTANT: Output ONLY a decimal number between 0 and 1 (e.g., 0.85). No other text."
                        llm_output = self._call_llm_with_retry(self.system_prompt, user_prompt_retry)
                        if not llm_output:
                            return None
            
            return None

        except Exception as e:
            self.logger.error(f"Error calculating G-Eval score: {e}")
            return None


def calculate_geval(product_summary_df: pd.DataFrame, all_reviews_df: pd.DataFrame, config: dict, dataset_name: str) -> pd.DataFrame:
    """
    Calculate G-Eval scores for product summaries.
    
    G-Eval measures the percentage of faithful opinions in the summary that are 
    clearly supported by the source review documents.
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary
        all_reviews_df (pd.DataFrame): DataFrame with columns:
                                      productcode, all_source_reviews
        config (dict): Configuration dictionary with geval_model parameter
        dataset_name (str): Dataset name ('space' or 'peersum')
    
    Returns:
        pd.DataFrame: DataFrame with columns:
                     productcode, data_type, geval_score
    """
    
    print(f"\n{'='*60}")
    print(f"📊 Computing G-Eval Scores for {dataset_name.upper()}")
    print(f"{'='*60}")
    
    # Validate productcode overlap
    product_codes_summary = set(product_summary_df['productcode'].unique())
    product_codes_reviews = set(all_reviews_df['productcode'].unique())
    
    if product_codes_summary != product_codes_reviews:
        missing_in_reviews = product_codes_summary - product_codes_reviews
        missing_in_summary = product_codes_reviews - product_codes_summary
        
        if missing_in_reviews:
            logger.warning(f"Product codes in summary but not in reviews: {missing_in_reviews}")
        if missing_in_summary:
            logger.warning(f"Product codes in reviews but not in summary: {missing_in_summary}")
    
    # Merge dataframes
    merged_df = pd.merge(
        product_summary_df[['productcode', 'data_type', 'product_summary']],
        all_reviews_df[['productcode', 'all_source_reviews']],
        on='productcode',
        how='inner'
    )
    
    print(f"✅ Evaluating {len(merged_df)} products")
    
    # Initialize evaluator
    model_name = config["geval_model"]
    evaluator = GEvalEvaluator(model=model_name, dataset_name=dataset_name, max_retries=3)
    
    results = []
    
    for idx, row in merged_df.iterrows():
        productcode = row['productcode']
        data_type = row['data_type']
        product_summary = row['product_summary']
        all_source_reviews = row['all_source_reviews']
        
        # Handle None/null values
        if pd.isna(product_summary) or product_summary is None or not product_summary:
            logger.warning(f"Product {productcode} has no product_summary, setting G-Eval score to 0")
            geval_score = 0.0
        elif pd.isna(all_source_reviews) or all_source_reviews is None or not all_source_reviews:
            logger.warning(f"Product {productcode} has no source reviews, setting G-Eval score to 0")
            geval_score = 0.0
        else:
            # Evaluate G-Eval score
            geval_score = evaluator.evaluate_single(
                source_documents=all_source_reviews,
                generation_summary=product_summary
            )
            
            # If evaluation failed, set to 0
            if geval_score is None:
                logger.error(f"G-Eval evaluation failed for product {productcode}, setting score to 0")
                geval_score = 0.0
        
        results.append({
            'productcode': productcode,
            'data_type': data_type,
            'product_summary': product_summary,
            'all_source_reviews': all_source_reviews,
            'geval_score': geval_score
        })
        
        # Print progress every 5 products
        if (idx + 1) % 5 == 0:
            print(f"   Processed {idx + 1}/{len(merged_df)} products...")
    
    results_df = pd.DataFrame(results)
    
    return results_df

