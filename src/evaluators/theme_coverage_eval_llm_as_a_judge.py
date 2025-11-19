import pandas as pd
import numpy as np
import logging
import json
import time
from typing import Dict, Any, List, Optional
from sklearn.metrics import precision_score, recall_score, f1_score
from openai import OpenAI
import os


class ThemeCoverageLLMEvaluator:
    """
    Evaluator for measuring theme coverage in product summaries using LLM evaluation.
    Compares original themes with LLM-detected themes to calculate F1, Precision, and Recall.
    """

    def __init__(self, model: str = "gpt-4o-mini", max_retries: int = 3):
        """
        Initializes the ThemeCoverageLLMEvaluator.

        Args:
            model (str): LLM model to use for theme coverage evaluation.
            max_retries (int): Maximum number of retries for JSON parsing failures.
        """
        self.model = model
        self.max_retries = max_retries
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"ThemeCoverageLLMEvaluator initialized with model: {model}")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def _load_prompts(self):
        """Load system and user prompts for theme coverage evaluation."""
        try:
            with open('prompts/space_theme_coverage_eval_system_prompt.txt', 'r', encoding='utf-8') as f:
                self.system_prompt = f.read()
            with open('prompts/space_theme_coverage_eval_user_prompt.txt', 'r', encoding='utf-8') as f:
                self.user_prompt_template = f.read()
            self.logger.info("Theme coverage LLM prompts loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load theme coverage prompts: {e}")
            self.system_prompt = None
            self.user_prompt_template = None

    def _call_llm_with_retry(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """
        Call LLM with retry mechanism for JSON parsing failures.
        
        Args:
            system_prompt (str): System prompt for the LLM.
            user_prompt (str): User prompt for the LLM.
            
        Returns:
            Optional[str]: LLM response or None if all retries failed.
        """
        for attempt in range(self.max_retries):
            try:
                # Use json_object response format instead of json_schema with strict mode
                response_format = {"type": "json_object"}
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    response_format=response_format,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.1,
                    presence_penalty=0.0,
                    frequency_penalty=0.0,
                    logprobs=False
                )
                
                output = response.choices[0].message.content.strip()
                
                # Parse and validate JSON
                try:
                    parsed_json = json.loads(output)
                    self.logger.debug(f"LLM response parsed successfully on attempt {attempt + 1}")
                    return output
                except json.JSONDecodeError as e:
                    self.logger.warning(f"JSON parsing failed on attempt {attempt + 1}: {e}")
                    if attempt < self.max_retries - 1:
                        # Exponential backoff
                        wait_time = 2 ** attempt
                        self.logger.info(f"Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                        continue
                    else:
                        self.logger.error("All retries failed for JSON parsing")
                        return None
                        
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

    def _validate_llm_response(self, response_dict: Dict[str, str], original_themes: List[str]) -> bool:
        """
        Validate LLM response for theme coverage evaluation.
        Missing themes are expected and valid - only fail on extra themes or invalid values.
        
        Args:
            response_dict (Dict[str, str]): Parsed LLM response.
            original_themes (List[str]): Original theme names.
            
        Returns:
            bool: True if response is valid, False otherwise.
        """
        response_themes = set(response_dict.keys())
        original_themes_set = set(original_themes)
        
        # Check for missing themes (expected behavior - log as info)
        missing_themes = original_themes_set - response_themes
        if missing_themes:
            self.logger.info(f"LLM correctly identified missing themes: {missing_themes}")
        
        # Check for extra themes (hallucinations - this is an error)
        extra_themes = response_themes - original_themes_set
        if extra_themes:
            self.logger.warning(f"LLM response contains extra themes (hallucinations): {extra_themes}")
            return False
        
        # Check that all values are "yes" or "no"
        valid_values = {"yes", "no"}
        for theme, value in response_dict.items():
            if value.lower() not in valid_values:
                self.logger.warning(f"Invalid value for theme '{theme}': {value}")
                return False
        
        return True

    def evaluate_single(self, product_summary: str, original_themes: List[str], theme_summaries: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Evaluate theme coverage using LLM and calculate F1, Precision, Recall.

        Args:
            product_summary (str): The product-level summary text.
            original_themes (List[str]): List of original theme names.
            theme_summaries (Dict[str, str]): Dictionary mapping theme names to their summaries.

        Returns:
            Dict[str, Any]: Dictionary containing F1, Precision, and Recall scores.
        """
        try:
            if not product_summary or not original_themes:
                self.logger.warning("Empty product summary or theme list")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }

            # Load prompts if not already loaded
            if not hasattr(self, 'system_prompt') or not self.system_prompt:
                self._load_prompts()
            
            if not self.system_prompt or not self.user_prompt_template:
                self.logger.error("Failed to load prompts for theme coverage evaluation")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }

            # Construct theme_summary_dict as JSON string
            if theme_summaries is None:
                # Fallback: create empty dict if not provided
                theme_summaries = {}
            
            # Convert dict to JSON string for prompt
            theme_summary_dict = json.dumps(theme_summaries, indent=2)

            # Format user prompt
            user_prompt = self.user_prompt_template.format(
                summary_text=product_summary,
                theme_summary_dict=theme_summary_dict,
                themes_list=original_themes
            )

            # Call LLM with retry mechanism
            llm_output = self._call_llm_with_retry(self.system_prompt, user_prompt)
            if not llm_output:
                self.logger.error("Failed to get valid LLM response after all retries")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }

            # Parse LLM response
            try:
                response_dict = json.loads(llm_output)
            except json.JSONDecodeError as e:
                self.logger.error(f"Failed to parse LLM response as JSON: {e}")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }

            # Validate response
            if not self._validate_llm_response(response_dict, original_themes):
                self.logger.error("LLM response validation failed")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }

            # Get predicted themes (themes marked as "yes")
            predicted_themes = [theme for theme, value in response_dict.items() if value.lower() == "yes"]

            # Convert to sets for comparison
            true_set = set(original_themes)
            pred_set = set(predicted_themes)

            # Build binary label vectors for sklearn metrics
            all_themes = sorted(set(true_set) | set(pred_set))
            y_true = [1 if theme in true_set else 0 for theme in all_themes]
            y_pred = [1 if theme in pred_set else 0 for theme in all_themes]

            # Calculate metrics
            f1 = f1_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)

            self.logger.info(f"Theme coverage metrics - F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")

            return {
                "theme_coverage_f1": float(f1),
                "theme_coverage_precision": float(precision),
                "theme_coverage_recall": float(recall)
            }

        except Exception as e:
            self.logger.error(f"Error calculating theme coverage LLM metrics: {e}")
            return {
                "theme_coverage_f1": None,
                "theme_coverage_precision": None,
                "theme_coverage_recall": None
            }


def calculate_theme_coverage(product_summary_df, config):
    """
    Calculate theme coverage metrics for product summaries using LLM as a judge.
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary, 
                                          theme (list), theme_summary_with_theme_names (str)
        config (dict): Configuration dictionary with theme_coverage_eval_model
    
    Returns:
        pd.DataFrame: DataFrame with columns:
                     productcode, data_type, theme_coverage_f1, 
                     theme_coverage_precision, theme_coverage_recall
    """
    
    print(f"\n{'='*60}")
    print(f"📊 Computing Theme Coverage using LLM as Judge")
    print(f"{'='*60}")
    
    # Initialize evaluator
    model_name = config.get("theme_coverage_eval_model", "gpt-4o-mini")
    evaluator = ThemeCoverageLLMEvaluator(model=model_name, max_retries=3)
    
    results = []
    
    for idx, row in product_summary_df.iterrows():
        productcode = row['productcode']
        data_type = row['data_type']
        product_summary = row['product_summary']
        original_themes = row['theme']
        theme_summary_with_theme_names = row['theme_summary_with_theme_names']
        
        # Convert numpy array to Python list to avoid boolean ambiguity issues
        if isinstance(original_themes, np.ndarray):
            original_themes = original_themes.tolist()
        
        # Handle None/null values
        if pd.isna(product_summary) or product_summary is None:
            print(f"⚠️  WARNING: Product {productcode} has no product_summary, skipping theme coverage")
            results.append({
                'productcode': productcode,
                'data_type': data_type,
                'theme_coverage_f1': None,
                'theme_coverage_precision': None,
                'theme_coverage_recall': None
            })
            continue
        # Check if themes are missing or empty
        is_empty = False
        if isinstance(original_themes, (list, np.ndarray)):
            is_empty = len(original_themes) == 0
        else:
            is_empty = pd.isna(original_themes)
        
        if is_empty:
            print(f"⚠️  WARNING: Product {productcode} has no themes, skipping theme coverage")
            results.append({
                'productcode': productcode,
                'data_type': data_type,
                'theme_coverage_f1': None,
                'theme_coverage_precision': None,
                'theme_coverage_recall': None
            })
            continue
        
        # Parse theme_summary_with_theme_names into a dict
        # Format: "Theme1: summary1\nTheme2: summary2"
        theme_summaries_dict = {}
        if pd.notna(theme_summary_with_theme_names) and theme_summary_with_theme_names:
            try:
                lines = theme_summary_with_theme_names.split('\n')
                for line in lines:
                    if ':' in line:
                        theme, summary = line.split(':', 1)
                        theme_summaries_dict[theme.strip()] = summary.strip()
            except Exception as e:
                print(f"⚠️  WARNING: Failed to parse theme summaries for {productcode}: {e}")
                theme_summaries_dict = {}
        
        # Evaluate theme coverage
        metrics = evaluator.evaluate_single(
            product_summary=product_summary,
            original_themes=original_themes,
            theme_summaries=theme_summaries_dict
        )
        
        results.append({
            'productcode': productcode,
            'data_type': data_type,
            'theme_coverage_f1': metrics['theme_coverage_f1'],
            'theme_coverage_precision': metrics['theme_coverage_precision'],
            'theme_coverage_recall': metrics['theme_coverage_recall']
        })
        
        # Print progress every 10 products
        if (idx + 1) % 10 == 0:
            print(f"   Processed {idx + 1}/{len(product_summary_df)} products...")
    
    results_df = pd.DataFrame(results)
    
    print(f"\n📊 Theme Coverage Calculation Complete:")
    print(f"   Total products evaluated: {len(results_df)}")
    
    # Calculate averages only for non-null values
    valid_results = results_df.dropna(subset=['theme_coverage_f1'])
    if len(valid_results) > 0:
        print(f"   Average Theme Coverage F1: {valid_results['theme_coverage_f1'].mean():.4f}")
        print(f"   Average Theme Coverage Precision: {valid_results['theme_coverage_precision'].mean():.4f}")
        print(f"   Average Theme Coverage Recall: {valid_results['theme_coverage_recall'].mean():.4f}")
    
    return results_df

