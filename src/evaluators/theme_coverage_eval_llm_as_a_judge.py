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

    def __init__(self, model: str = "gpt-4o-mini", max_retries: int = 3, reasoning_max_retries: int = 2):
        """
        Initializes the ThemeCoverageLLMEvaluator.

        Args:
            model (str): LLM model to use for theme coverage evaluation.
            max_retries (int): Maximum number of retries for JSON parsing failures.
            reasoning_max_retries (int): Maximum number of retries specifically for reasoning extraction.
        """
        self.model = model
        self.max_retries = max_retries
        self.reasoning_max_retries = reasoning_max_retries
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"ThemeCoverageLLMEvaluator initialized with model: {model}")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def _load_prompts(self):
        """Load system and user prompts for theme coverage evaluation."""
        try:
            with open('prompts/space_dataset/evaluation/space_theme_coverage_eval_system_prompt.txt', 'r', encoding='utf-8') as f:
                self.system_prompt = f.read()
            with open('prompts/space_dataset/evaluation/space_theme_coverage_eval_user_prompt.txt', 'r', encoding='utf-8') as f:
                self.user_prompt_template = f.read()
            self.logger.info("Theme coverage LLM prompts loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load theme coverage prompts: {e}")
            self.system_prompt = None
            self.user_prompt_template = None

    def _call_llm_with_retry(self, system_prompt: str, user_prompt: str, check_reasoning: bool = False) -> Optional[str]:
        """
        Call LLM with retry mechanism for JSON parsing failures.
        
        Args:
            system_prompt (str): System prompt for the LLM.
            user_prompt (str): User prompt for the LLM.
            check_reasoning (bool): If True, retry if 'reasoning' key is missing or empty.
            
        Returns:
            Optional[str]: LLM response or None if all retries failed.
        """
        max_attempts = self.reasoning_max_retries if check_reasoning else self.max_retries
        
        for attempt in range(max_attempts):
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
                    
                    # If check_reasoning is True, validate that 'reasoning' and 'output' keys exist
                    if check_reasoning:
                        if 'reasoning' not in parsed_json or not parsed_json['reasoning']:
                            self.logger.warning(f"'reasoning' key missing or empty on attempt {attempt + 1}")
                            if attempt < max_attempts - 1:
                                wait_time = 2 ** attempt
                                self.logger.info(f"Retrying in {wait_time} seconds...")
                                time.sleep(wait_time)
                                continue
                            else:
                                self.logger.error("All retries failed: 'reasoning' key missing or empty")
                                return None
                        
                        if 'output' not in parsed_json or not parsed_json['output']:
                            self.logger.warning(f"'output' key missing or empty on attempt {attempt + 1}")
                            if attempt < max_attempts - 1:
                                wait_time = 2 ** attempt
                                self.logger.info(f"Retrying in {wait_time} seconds...")
                                time.sleep(wait_time)
                                continue
                            else:
                                self.logger.error("All retries failed: 'output' key missing or empty")
                                return None
                    
                    self.logger.debug(f"LLM response parsed successfully on attempt {attempt + 1}")
                    return output
                except json.JSONDecodeError as e:
                    self.logger.warning(f"JSON parsing failed on attempt {attempt + 1}: {e}")
                    if attempt < max_attempts - 1:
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
                if attempt < max_attempts - 1:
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

    def evaluate_single(self, product_summary: str, original_themes: List[str], theme_summaries: Dict[str, str] = None) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Evaluate theme coverage using LLM and calculate F1, Precision, Recall.

        Args:
            product_summary (str): The product-level summary text.
            original_themes (List[str]): List of original theme names.
            theme_summaries (Dict[str, str]): Dictionary mapping theme names to their summaries.

        Returns:
            tuple: (metrics_dict, reasoning_dict) where:
                - metrics_dict contains F1, Precision, and Recall scores
                - reasoning_dict contains yes_themes, no_themes, and reasoning
        """
        try:
            # Default empty reasoning dict
            empty_reasoning = {
                "yes_themes": "[]",
                "no_themes": "[]",
                "reasoning": "{}"
            }
            
            if not product_summary or not original_themes:
                self.logger.warning("Empty product summary or theme list")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }, empty_reasoning

            # Load prompts if not already loaded
            if not hasattr(self, 'system_prompt') or not self.system_prompt:
                self._load_prompts()
            
            if not self.system_prompt or not self.user_prompt_template:
                self.logger.error("Failed to load prompts for theme coverage evaluation")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }, empty_reasoning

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

            # Call LLM with retry mechanism (check for reasoning)
            llm_output = self._call_llm_with_retry(self.system_prompt, user_prompt, check_reasoning=True)
            if not llm_output:
                self.logger.error("Failed to get valid LLM response after all retries")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }, empty_reasoning

            # Parse LLM response
            try:
                full_response = json.loads(llm_output)
            except json.JSONDecodeError as e:
                self.logger.error(f"Failed to parse LLM response as JSON: {e}")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }, empty_reasoning
            
            # Extract reasoning and output sections
            reasoning_dict = full_response.get('reasoning', {})
            output_dict = full_response.get('output', {})
            
            if not output_dict:
                self.logger.error("LLM response missing 'output' section")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }, empty_reasoning

            # Validate response (only validate the output section)
            if not self._validate_llm_response(output_dict, original_themes):
                self.logger.error("LLM response validation failed")
                return {
                    "theme_coverage_f1": None,
                    "theme_coverage_precision": None,
                    "theme_coverage_recall": None
                }, empty_reasoning

            # Get predicted themes (themes marked as "yes")
            predicted_themes = [theme for theme, value in output_dict.items() if value.lower() == "yes"]
            
            # Get yes_themes and no_themes lists
            yes_themes = [theme for theme, value in output_dict.items() if value.lower() == "yes"]
            no_themes = [theme for theme, value in output_dict.items() if value.lower() == "no"]
            
            # Convert to JSON strings for CSV storage
            yes_themes_json = json.dumps(yes_themes)
            no_themes_json = json.dumps(no_themes)
            reasoning_json = json.dumps(reasoning_dict, indent=2)  # Indented for readability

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

            metrics_dict = {
                "theme_coverage_f1": float(f1),
                "theme_coverage_precision": float(precision),
                "theme_coverage_recall": float(recall)
            }
            
            reasoning_result = {
                "yes_themes": yes_themes_json,
                "no_themes": no_themes_json,
                "reasoning": reasoning_json
            }
            
            return metrics_dict, reasoning_result

        except Exception as e:
            self.logger.error(f"Error calculating theme coverage LLM metrics: {e}")
            return {
                "theme_coverage_f1": None,
                "theme_coverage_precision": None,
                "theme_coverage_recall": None
            }, empty_reasoning


def calculate_theme_coverage(product_summary_df, config):
    """
    Calculate theme coverage metrics for product summaries using LLM as a judge.
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary, 
                                          theme (list), theme_summary_with_theme_names (str)
        config (dict): Configuration dictionary with theme_coverage_eval_model
    
    Returns:
        tuple: (metrics_df, reasoning_df) where:
            - metrics_df: DataFrame with columns (productcode, data_type, theme_coverage_f1, 
                         theme_coverage_precision, theme_coverage_recall)
            - reasoning_df: DataFrame with columns (productcode, data_type, product_summary,
                           theme_summary_with_theme_names, yes_themes, no_themes, reasoning)
    """
    
    print(f"\n{'='*60}")
    print(f"📊 Computing Theme Coverage using LLM as Judge")
    print(f"{'='*60}")
    
    # Initialize evaluator
    model_name = config.get("theme_coverage_eval_model", "gpt-4o-mini")
    evaluator = ThemeCoverageLLMEvaluator(model=model_name, max_retries=3, reasoning_max_retries=2)
    
    metrics_results = []
    reasoning_results = []
    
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
            metrics_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'theme_coverage_f1': None,
                'theme_coverage_precision': None,
                'theme_coverage_recall': None
            })
            reasoning_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'product_summary': None,
                'theme_summary_with_theme_names': theme_summary_with_theme_names,
                'yes_themes': "[]",
                'no_themes': "[]",
                'reasoning': "{}"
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
            metrics_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'theme_coverage_f1': None,
                'theme_coverage_precision': None,
                'theme_coverage_recall': None
            })
            reasoning_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'product_summary': product_summary,
                'theme_summary_with_theme_names': theme_summary_with_theme_names,
                'yes_themes': "[]",
                'no_themes': "[]",
                'reasoning': "{}"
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
        metrics, reasoning = evaluator.evaluate_single(
            product_summary=product_summary,
            original_themes=original_themes,
            theme_summaries=theme_summaries_dict
        )
        
        metrics_results.append({
            'productcode': productcode,
            'data_type': data_type,
            'theme_coverage_f1': metrics['theme_coverage_f1'],
            'theme_coverage_precision': metrics['theme_coverage_precision'],
            'theme_coverage_recall': metrics['theme_coverage_recall']
        })
        
        reasoning_results.append({
            'productcode': productcode,
            'data_type': data_type,
            'product_summary': product_summary,
            'theme_summary_with_theme_names': theme_summary_with_theme_names,
            'yes_themes': reasoning['yes_themes'],
            'no_themes': reasoning['no_themes'],
            'reasoning': reasoning['reasoning']
        })
        
        # Print progress every 10 products
        if (idx + 1) % 10 == 0:
            print(f"   Processed {idx + 1}/{len(product_summary_df)} products...")
    
    metrics_df = pd.DataFrame(metrics_results)
    reasoning_df = pd.DataFrame(reasoning_results)
    
    print(f"\n📊 Theme Coverage Calculation Complete:")
    print(f"   Total products evaluated: {len(metrics_df)}")
    
    # Calculate averages only for non-null values
    valid_results = metrics_df.dropna(subset=['theme_coverage_f1'])
    if len(valid_results) > 0:
        print(f"   Average Theme Coverage F1: {valid_results['theme_coverage_f1'].mean():.4f}")
        print(f"   Average Theme Coverage Precision: {valid_results['theme_coverage_precision'].mean():.4f}")
        print(f"   Average Theme Coverage Recall: {valid_results['theme_coverage_recall'].mean():.4f}")
    
    return metrics_df, reasoning_df

