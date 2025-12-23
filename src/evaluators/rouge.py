import pandas as pd
import numpy as np
from rouge_score import rouge_scorer


def calculate_rouge_f1(product_summary_df, space_golden_summary_df, dataset_name):
    """
    Calculate ROUGE-F1 score for product summaries against golden summaries.
    
    Uses only the first golden summary (SPACE) or the single golden summary (PeerSUM) for comparison.
    For each product:
    1. Calculate ROUGE-1, ROUGE-2, ROUGE-Lsum F1 scores
    2. Return individual metric scores per product
    3. Calculate final ROUGE-F1 as: mean(ROUGE-1) + mean(ROUGE-2) + mean(ROUGE-Lsum) / 3
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary
        space_golden_summary_df (pd.DataFrame): DataFrame with columns:
                                               productcode, golden_summary
                                               - SPACE: golden_summary is list [v1, v2, v3]
                                               - PeerSUM: golden_summary is string
        dataset_name (str): Name of dataset ('space' or 'peersum')
    
    Returns:
        pd.DataFrame: Per-product scores with columns:
                     productcode, data_type, rouge1_f1, rouge2_f1, rougel_f1
    """
    
    # Validate productcode overlap
    product_codes_summary = set(product_summary_df['productcode'].unique())
    product_codes_golden = set(space_golden_summary_df['productcode'].unique())
    
    # if product_codes_summary != product_codes_golden:
    #     missing_in_golden = product_codes_summary - product_codes_golden
        # missing_in_summary = product_codes_golden - product_codes_summary
        
        # error_msg = []
        # if missing_in_golden:
        #     error_msg.append(f"Product codes in summary but not in golden: {missing_in_golden}")
        # if missing_in_summary:
        #     error_msg.append(f"Product codes in golden but not in summary: {missing_in_summary}")
        
        # raise ValueError(
        #     f"Productcode mismatch between dataframes!\n"
        #     f"Summary has {len(product_codes_summary)} products, "
        #     f"Golden has {len(product_codes_golden)} products.\n"
        #     + "\n".join(error_msg)
        # )
    
    # print(f"✅ Productcode validation passed: {len(product_codes_summary)} products match perfectly")
    
    # Initialize ROUGE scorer with rougeLsum for multi-sentence summaries
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeLsum'], use_stemmer=True)
    
    # Merge dataframes on productcode
    merged_df = pd.merge(
        product_summary_df[['productcode', 'data_type', 'product_summary']],
        space_golden_summary_df[['productcode', 'golden_summary']],
        on='productcode',
        how='inner'
    )
    
    # Collect all individual metric scores for final aggregation
    all_rouge1_f1 = []
    all_rouge2_f1 = []
    all_rougel_f1 = []
    
    results = []
    
    for idx, row in merged_df.iterrows():
        productcode = row['productcode']
        data_type = row['data_type']
        product_summary = row['product_summary']
        golden_summary_data = row['golden_summary']
        
        # Handle None/null product summary
        if pd.isna(product_summary) or product_summary is None:
            print(f"⚠️  WARNING: Product {productcode} has no product_summary, setting ROUGE scores to 0")
            results.append({
                'productcode': productcode,
                'data_type': data_type,
                'product_summary': None,
                'golden_summary': None,
                'rouge1_f1': 0.0,
                'rouge2_f1': 0.0,
                'rougel_f1': 0.0
            })
            all_rouge1_f1.append(0.0)
            all_rouge2_f1.append(0.0)
            all_rougel_f1.append(0.0)
            continue
        
        # Get golden summary based on dataset
        if dataset_name == 'space':
            # SPACE format: list with [v1, v2, v3] - use first element (v1) only
            # Handle both list type and pandas object type containing list
            if isinstance(golden_summary_data, list) and len(golden_summary_data) > 0:
                golden_ref = golden_summary_data[0]  # v1 is first element
            elif hasattr(golden_summary_data, '__iter__') and not isinstance(golden_summary_data, str):
                # Handle numpy array or other iterable (convert to list first)
                try:
                    golden_list = list(golden_summary_data)
                    golden_ref = golden_list[0] if len(golden_list) > 0 else None
                except (TypeError, IndexError):
                    golden_ref = None
            else:
                golden_ref = None
        else:
            # PeerSUM format: direct string
            golden_ref = golden_summary_data
        
        # Handle missing golden summary
        if not golden_ref or pd.isna(golden_ref):
            print(f"⚠️  WARNING: Product {productcode} has no golden summary, setting ROUGE scores to 0")
            results.append({
                'productcode': productcode,
                'data_type': data_type,
                'product_summary': product_summary,
                'golden_summary': None,
                'rouge1_f1': 0.0,
                'rouge2_f1': 0.0,
                'rougel_f1': 0.0
            })
            all_rouge1_f1.append(0.0)
            all_rouge2_f1.append(0.0)
            all_rougel_f1.append(0.0)
            continue
        
        # Calculate ROUGE scores against golden reference
        scores = scorer.score(golden_ref, product_summary)
        
        # Extract F1 scores for each metric
        rouge1_f1 = scores['rouge1'].fmeasure
        rouge2_f1 = scores['rouge2'].fmeasure
        rougel_f1 = scores['rougeLsum'].fmeasure
        
        # Collect for aggregation
        all_rouge1_f1.append(rouge1_f1)
        all_rouge2_f1.append(rouge2_f1)
        all_rougel_f1.append(rougel_f1)
        
        results.append({
            'productcode': productcode,
            'data_type': data_type,
            'product_summary': product_summary,
            'golden_summary': golden_ref,
            'rouge1_f1': rouge1_f1,
            'rouge2_f1': rouge2_f1,
            'rougel_f1': rougel_f1
        })
    
    results_df = pd.DataFrame(results)
    
    # Calculate mean for each metric across all products
    mean_rouge1 = np.mean(all_rouge1_f1)
    mean_rouge2 = np.mean(all_rouge2_f1)
    mean_rougel = np.mean(all_rougel_f1)
    
    # Average of the three metric means
    final_rouge_f1 = (mean_rouge1 + mean_rouge2 + mean_rougel) / 3.0
    
    print(f"\n📊 ROUGE Calculation Complete:")
    print(f"   Total products evaluated: {len(results_df)}")
    print(f"   ROUGE-1 F1 (mean): {mean_rouge1:.4f}")
    print(f"   ROUGE-2 F1 (mean): {mean_rouge2:.4f}")
    print(f"   ROUGE-Lsum F1 (mean): {mean_rougel:.4f}")
    print(f"   Final ROUGE-F1 (average of 3 means): {final_rouge_f1:.4f}")
    
    return results_df
