import pandas as pd
import numpy as np
import logging
import json
import time
import concurrent.futures
from typing import Dict, Any, List, Optional
from sklearn.metrics import precision_score, recall_score, f1_score
from openai import OpenAI
import os

logger = logging.getLogger(__name__)


class ThemeCoverageFromPaperEvaluator:
    """
    Evaluator for measuring theme coverage using the paper's theme identification approach.
    Makes separate LLM calls (one per theme) to extract fragments from product summaries.
    Supports both SPACE (6 themes) and PeerSUM (5 themes) datasets.
    """

    def __init__(self, model: str = "gpt-4o-mini", dataset_name: str = "space", max_retries: int = 3):
        """
        Initialize the ThemeCoverageFromPaperEvaluator.

        Args:
            model (str): LLM model to use for theme identification.
            dataset_name (str): Dataset name ('space' or 'peersum').
            max_retries (int): Maximum number of retries for API failures.
        """
        self.model = model
        self.dataset_name = dataset_name
        self.max_retries = max_retries
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"ThemeCoverageFromPaperEvaluator initialized with model: {model}, dataset: {dataset_name}")
        
        # Initialize OpenAI client
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        
        # Set themes and prompt paths based on dataset
        if dataset_name == 'space':
            self.themes = ['Cleanliness', 'Rooms', 'Location', 'Staff & Service', 'Food', 'Building & Facilities']
            self.theme_prompt_files = {
                'Cleanliness': 'cleanliness_identification_prompt.txt',
                'Rooms': 'rooms_identification_prompt.txt',
                'Location': 'location_identification_prompt.txt',
                'Staff & Service': 'staff_and_service_identification_prompt.txt',
                'Food': 'food_identification_prompt.txt',
                'Building & Facilities': 'building_identification_prompt.txt'
            }
            self.prompt_base_path = 'prompts/space/theme_identification'
        else:  # peersum
            self.themes = ['Advancement', 'Novelty', 'Clarity', 'Compliance', 'Soundness']
            self.theme_prompt_files = {
                'Advancement': 'advancement_identification_prompt.txt',
                'Novelty': 'novelty_identification_prompt.txt',
                'Clarity': 'clarity_identification_prompt.txt',
                'Compliance': 'compliance_identification_prompt.txt',
                'Soundness': 'soundness_identification_prompt.txt'
            }
            self.prompt_base_path = 'prompts/peersum/theme_identification'
        
        # Load prompts
        self._load_prompts()

    def _load_prompts(self):
        """Load system prompts for each theme and the shared user prompt."""
        try:
            self.system_prompts = {}
            
            # Load theme-specific system prompts
            for theme_name, filename in self.theme_prompt_files.items():
                prompt_path = f'{self.prompt_base_path}/{filename}'
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    self.system_prompts[theme_name] = f.read()
            
            # Load shared user prompt template
            user_prompt_path = f'{self.prompt_base_path}/theme_identification_user_prompt.txt'
            with open(user_prompt_path, 'r', encoding='utf-8') as f:
                self.user_prompt_template = f.read()
            
            self.logger.info(f"Successfully loaded {len(self.system_prompts)} theme identification prompts for {self.dataset_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to load theme identification prompts for {self.dataset_name}: {e}")
            raise

    def _call_llm_with_retry(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        """
        Call LLM with retry mechanism for transient failures.
        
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

    def _extract_fragments_for_theme(self, product_summary: str, theme_name: str) -> str:
        """
        Extract fragments related to a specific theme from the product summary.
        
        Args:
            product_summary (str): The product summary text.
            theme_name (str): Name of the theme to extract.
            
        Returns:
            str: Raw LLM response with extracted fragments.
        """
        if theme_name not in self.system_prompts:
            self.logger.error(f"No system prompt found for theme: {theme_name}")
            return "Error: No system prompt"
        
        system_prompt = self.system_prompts[theme_name]
        user_prompt = self.user_prompt_template.format(product_summary=product_summary)
        
        llm_response = self._call_llm_with_retry(system_prompt, user_prompt)
        
        if llm_response is None:
            self.logger.error(f"Failed to extract fragments for theme: {theme_name}")
            return "Error: LLM call failed"
        
        return llm_response

    def _fragments_to_yes_no(self, llm_response: str) -> str:
        """
        Convert LLM fragment extraction response to "yes" or "no".
        
        Args:
            llm_response (str): Raw LLM response.
            
        Returns:
            str: "yes" if fragments found, "no" otherwise.
        """
        if not llm_response:
            return "no"
        
        # Check for common "no fragments" patterns
        llm_lower = llm_response.lower().strip()
        
        no_fragments_patterns = [
            "no related fragments",
            "no fragments",
            "none",
            "no relevant",
            "error:"
        ]
        
        for pattern in no_fragments_patterns:
            if pattern in llm_lower:
                return "no"
        
        # If there's substantial text content, assume fragments were found
        if len(llm_response.strip()) > 10:
            return "yes"
        
        return "no"

    def evaluate_single(self, product_summary: str, actual_themes_used: List[str]) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Evaluate theme coverage for a single product summary.
        
        Makes parallel LLM calls to extract fragments for each theme that was actually used
        to create the product summary.
        
        Args:
            product_summary (str): The product summary text.
            actual_themes_used (List[str]): List of themes actually used to create this product's summary.
            
        Returns:
            tuple: (metrics_dict, output_dict) where:
                - metrics_dict: F1, Precision, Recall scores
                - output_dict: yes_themes, no_themes, raw_llm_outputs
        """
        empty_output = {
            "actual_themes_used": "[]",
            "yes_themes": "[]",
            "no_themes": json.dumps(actual_themes_used),
            "raw_llm_outputs": "{}"
        }
        
        try:
            if not product_summary or pd.isna(product_summary):
                self.logger.warning("Empty product summary provided")
                return {
                    "theme_coverage_f1": 0.0,
                    "theme_coverage_precision": 0.0,
                    "theme_coverage_recall": 0.0
                }, empty_output
            
            if not actual_themes_used:
                self.logger.warning("No themes specified for this product")
                return {
                    "theme_coverage_f1": 0.0,
                    "theme_coverage_precision": 0.0,
                    "theme_coverage_recall": 0.0
                }, empty_output
            
            # Extract fragments for actual themes used in parallel
            raw_outputs = {}
            
            max_workers = len(actual_themes_used)  # Dynamic based on actual themes
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_theme = {
                    executor.submit(self._extract_fragments_for_theme, product_summary, theme): theme
                    for theme in actual_themes_used
                }
                
                for future in concurrent.futures.as_completed(future_to_theme):
                    theme = future_to_theme[future]
                    try:
                        raw_output = future.result()
                        raw_outputs[theme] = raw_output
                    except Exception as e:
                        self.logger.error(f"Error extracting fragments for theme {theme}: {e}")
                        raw_outputs[theme] = "Error: Exception occurred"
            
            # Convert fragments to yes/no
            theme_decisions = {
                theme: self._fragments_to_yes_no(raw_output)
                for theme, raw_output in raw_outputs.items()
            }
            
            # Build yes_themes and no_themes lists
            yes_themes = [theme for theme, decision in theme_decisions.items() if decision == "yes"]
            no_themes = [theme for theme, decision in theme_decisions.items() if decision == "no"]
            
            # Convert to JSON strings for CSV storage
            yes_themes_json = json.dumps(yes_themes)
            no_themes_json = json.dumps(no_themes)
            actual_themes_json = json.dumps(sorted(actual_themes_used))  # Store actual themes used
            raw_llm_outputs_json = json.dumps(raw_outputs, indent=2)
            
            # Calculate metrics
            # Ground truth: themes actually used to create this product's summary
            true_set = set(actual_themes_used)
            pred_set = set(yes_themes)
            
            # Build binary label vectors
            all_themes = sorted(actual_themes_used)
            y_true = [1 if theme in true_set else 0 for theme in all_themes]
            y_pred = [1 if theme in pred_set else 0 for theme in all_themes]
            
            # Calculate metrics
            f1 = f1_score(y_true, y_pred, zero_division=0)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            
            self.logger.info(f"Theme coverage (paper method) - F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
            self.logger.info(f"Detected themes: {yes_themes}")
            
            metrics_dict = {
                "theme_coverage_f1": float(f1),
                "theme_coverage_precision": float(precision),
                "theme_coverage_recall": float(recall)
            }
            
            output_dict = {
                "actual_themes_used": actual_themes_json,
                "yes_themes": yes_themes_json,
                "no_themes": no_themes_json,
                "raw_llm_outputs": raw_llm_outputs_json
            }
            
            return metrics_dict, output_dict

        except Exception as e:
            self.logger.error(f"Error in theme coverage evaluation: {e}")
            return {
                "theme_coverage_f1": None,
                "theme_coverage_precision": None,
                "theme_coverage_recall": None
            }, empty_output


def calculate_theme_coverage_from_paper(product_summary_df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate theme coverage using the paper's theme identification approach.
    Uses only the themes that were actually used to create each product's summary.
    Supports both SPACE (6 themes) and PeerSUM (5 themes) datasets.
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary, theme (list of themes)
        config (dict): Configuration dictionary (must include 'datasetname')
    
    Returns:
        tuple: (metrics_df, output_df) where:
            - metrics_df: DataFrame with columns (productcode, data_type, 
                         theme_coverage_f1, theme_coverage_precision, theme_coverage_recall)
            - output_df: DataFrame with columns (productcode, data_type, product_summary,
                        actual_themes_used, yes_themes, no_themes, raw_llm_outputs)
    """
    
    # Get dataset name from config
    dataset_name = config["datasetname"]
    
    # Validate that theme column exists
    if 'theme' not in product_summary_df.columns:
        raise ValueError("product_summary_df must contain 'theme' column with list of themes used per product")
    
    print(f"\n{'='*60}")
    print(f"📊 Computing Theme Coverage using Paper's Method (DYNAMIC per product)")
    print(f"   Dataset: {dataset_name.upper()}")
    print(f"   Using ACTUAL themes per product (not fixed theme count)")
    print(f"{'='*60}")
    
    # Initialize evaluator
    model_name = config["theme_coverage_eval_model"]
    evaluator = ThemeCoverageFromPaperEvaluator(model=model_name, dataset_name=dataset_name, max_retries=3)
    
    metrics_results = []
    output_results = []
    
    for idx, row in product_summary_df.iterrows():
        productcode = row['productcode']
        data_type = row['data_type']
        product_summary = row['product_summary']
        actual_themes_used = row['theme']
        
        # Convert to list if it's a numpy array, string, or other iterable
        if isinstance(actual_themes_used, str):
            import ast
            try:
                actual_themes_used = ast.literal_eval(actual_themes_used)
            except Exception as e:
                logger.error(f"Product {productcode}: Failed to parse theme string: {e}")
                actual_themes_used = None
        elif hasattr(actual_themes_used, '__iter__') and not isinstance(actual_themes_used, (list, str)):
            # Convert numpy array or other iterable to list
            actual_themes_used = list(actual_themes_used)
        
        # Handle None/empty themes
        if not isinstance(actual_themes_used, list) or len(actual_themes_used) == 0:
            logger.warning(f"Product {productcode} has no themes specified, setting all scores to 0")
            metrics_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'theme_coverage_f1': 0.0,
                'theme_coverage_precision': 0.0,
                'theme_coverage_recall': 0.0
            })
            output_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'product_summary': product_summary,
                'actual_themes_used': "[]",
                'yes_themes': "[]",
                'no_themes': "[]",
                'raw_llm_outputs': "{}"
            })
            continue
        
        # Handle None/null product summary
        if pd.isna(product_summary) or product_summary is None:
            logger.warning(f"Product {productcode} has no product_summary, setting all scores to 0")
            metrics_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'theme_coverage_f1': 0.0,
                'theme_coverage_precision': 0.0,
                'theme_coverage_recall': 0.0
            })
            output_results.append({
                'productcode': productcode,
                'data_type': data_type,
                'product_summary': None,
                'actual_themes_used': json.dumps(actual_themes_used),
                'yes_themes': "[]",
                'no_themes': json.dumps(actual_themes_used),
                'raw_llm_outputs': "{}"
            })
            continue
        
        # Evaluate theme coverage with actual themes used
        metrics, output = evaluator.evaluate_single(product_summary, actual_themes_used)
        
        metrics_results.append({
            'productcode': productcode,
            'data_type': data_type,
            **metrics
        })
        
        output_results.append({
            'productcode': productcode,
            'data_type': data_type,
            'product_summary': product_summary,
            **output
        })
        
        # Print progress every 5 products
        if (idx + 1) % 5 == 0:
            print(f"   Processed {idx + 1}/{len(product_summary_df)} products...")
    
    metrics_df = pd.DataFrame(metrics_results)
    output_df = pd.DataFrame(output_results)
    
    print(f"\n📊 Theme Coverage (Paper Method) Complete:")
    print(f"   Total products evaluated: {len(metrics_df)}")
    print(f"   Average F1: {metrics_df['theme_coverage_f1'].mean():.4f}")
    print(f"   Average Precision: {metrics_df['theme_coverage_precision'].mean():.4f}")
    print(f"   Average Recall: {metrics_df['theme_coverage_recall'].mean():.4f}")
    
    return metrics_df, output_df

