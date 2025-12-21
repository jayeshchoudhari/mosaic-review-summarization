import os
import logging
import valohai
import pandas as pd
import json
from utils.auth import init_secrets
from utils import create_alias
from utils.push.vh_utils import get_config

# Initialize secrets
init_secrets()

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler("process_step2_data.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")

def extract_theme_data_from_consolidated_output(consolidated_output_str):
    """
    Extract theme, aspect, opinion, and sentiment data from consolidated_model_output_updated.
    Returns a list of dictionaries with the extracted data.
    """
    extracted_data = []
    
    try:
        # Parse the JSON string
        consolidated_data = json.loads(consolidated_output_str)
        
        # Iterate through each theme (category) in the consolidated output
        for theme, value in consolidated_data.items():
            if isinstance(value, list):
                # Multiple entries for this theme
                for item in value:
                    extracted_data.append({
                        'theme': theme,
                        'aspect': item.get('aspect', ''),
                        'opinion': item.get('opinion', ''),
                        'sentiment': item.get('sentiment', '')
                    })
            elif isinstance(value, dict):
                # Single entry for this theme
                extracted_data.append({
                    'theme': theme,
                    'aspect': value.get('aspect', ''),
                    'opinion': value.get('opinion', ''),
                    'sentiment': value.get('sentiment', '')
                })
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse consolidated_model_output_updated: {e}")
        logger.error(f"Raw data: {consolidated_output_str[:200]}...")
        return []
    except Exception as e:
        logger.error(f"Unexpected error extracting theme data: {e}")
        return []
    
    return extracted_data

def process_step2_data():
    """
    Process step2 output data to extract theme, aspect, opinion, and sentiment columns.
    """
    logger.info("Starting data processing step...")
    
    # Load step2 output data
    step2_data = pd.read_parquet(valohai.inputs("process_llm_input").path())
    logger.info(f"Loaded step2 data with shape: {step2_data.shape}")
    logger.info(f"Columns in step2 data: {list(step2_data.columns)}")
    
    # Check if consolidated_model_output_updated column exists
    if 'consolidated_model_output_updated' not in step2_data.columns:
        logger.error("consolidated_model_output_updated column not found in step2 data!")
        logger.error(f"Available columns: {list(step2_data.columns)}")
        raise ValueError("consolidated_model_output_updated column not found")
    
    # Process each row to extract theme data
    all_extracted_data = []
    
    for idx, row in step2_data.iterrows():
        reviewid = row['reviewid']
        productcode = row['productcode']
        data_type = row['data_type']
        consolidated_output_updated = row['consolidated_model_output_updated']
        
        # Extract theme data
        theme_data_list = extract_theme_data_from_consolidated_output(consolidated_output_updated)
        
        # If no theme data was extracted (empty consolidated output), still include the review
        if not theme_data_list:
            # Add a single row for reviews with no themes to ensure they're not lost
            row_data = {
                'productcode': productcode,
                'data_type': data_type,
                'reviewid': reviewid,
                'review_text': row.get('review_text', ''),
                'consolidated_model_output_updated': consolidated_output_updated,
                'theme': '',  # Empty theme for reviews with no categories
                'aspect': '',
                'opinion': '',
                'sentiment': ''
            }
            all_extracted_data.append(row_data)
        else:
            # Add reviewid and other relevant columns to each extracted row
            for theme_data in theme_data_list:
                row_data = {
                    'productcode': productcode,
                    'data_type': data_type,
                    'reviewid': reviewid,
                    'review_text': row.get('review_text', ''),
                    'consolidated_model_output_updated': consolidated_output_updated,
                    'theme': theme_data['theme'],
                    'aspect': theme_data['aspect'],
                    'opinion': theme_data['opinion'],
                    'sentiment': theme_data['sentiment']
                }
                
                all_extracted_data.append(row_data)
        
        if (idx + 1) % 100 == 0:
            logger.info(f"Processed {idx + 1}/{len(step2_data)} reviews...")
    
    # Create DataFrame from extracted data
    processed_df = pd.DataFrame(all_extracted_data)
    
    logger.info(f"Extracted data shape: {processed_df.shape}")
    logger.info(f"Columns in processed data: {list(processed_df.columns)}")
    
    if len(processed_df) > 0:
        logger.info("Sample of extracted data:")
        logger.info(processed_df.head())
        
        # Log theme distribution
        theme_counts = processed_df['theme'].value_counts()
        logger.info(f"Theme distribution (top 10):")
        logger.info(theme_counts.head(10))
        
        # Log sentiment distribution
        sentiment_counts = processed_df['sentiment'].value_counts()
        logger.info(f"Sentiment distribution:")
        logger.info(sentiment_counts)
    
    return processed_df

if __name__ == "__main__":
    try:
        # Load config
        config = get_config()

        dataset_name = valohai.parameters("datasetname").value
        model_name = valohai.parameters("modelname").value
        
        # Process the data
        processed_data = process_step2_data()
        
        if len(processed_data) > 0:
            # Save processed data
            # Add model name to filename for differentiation (use extraction model from step 1)
            # Extract model name after provider prefix (e.g., "meta-llama/Model-Name" -> "Model_Name")
            full_model_name = config['system_prompt_model_list'][0]
            model_name_only = full_model_name.split('/')[-1] if '/' in full_model_name else full_model_name
            model_name_safe = model_name_only.replace('-', '_')
            output_path = valohai.outputs().path(f'absa_output_{model_name}_{dataset_name}.parquet')
            processed_data.to_parquet(output_path, index=False)
            logger.info(f"Processed data saved to: {output_path}")
            
            # Create alias for downstream steps
            create_alias(output_path, f'absa_output_{model_name}_{dataset_name}_current')
            logger.info(f"Created alias: absa_output_{model_name}_{dataset_name}_current")
            
            logger.info(f"Processing complete! Extracted {len(processed_data)} theme entries from step2 data.")
        else:
            logger.error("No data was processed! Check input data and processing logic.")
            
    except Exception as e:
        logger.error(f"Processing failed with error: {e}")
        raise