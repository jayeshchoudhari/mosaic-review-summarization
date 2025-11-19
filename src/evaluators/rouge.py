import pandas as pd
from rouge_score import rouge_scorer


def calculate_rouge_f1(product_summary_df, space_golden_summary_df):
    """
    Calculate ROUGE-F1 score for product summaries against golden summaries.
    
    ROUGE-F1 is the average F1 of ROUGE-1, ROUGE-2, and ROUGE-L.
    For each product, we compare against 3 golden summary versions (v1, v2, v3)
    and take the maximum score.
    
    Args:
        product_summary_df (pd.DataFrame): DataFrame with columns:
                                          productcode, data_type, product_summary
        space_golden_summary_df (pd.DataFrame): DataFrame with columns:
                                               productcode, data_type, golden_summary (dict with v1, v2, v3)
    
    Returns:
        pd.DataFrame: DataFrame with columns:
                     productcode, data_type, rouge_f1_score
    """
    
    # Validate productcode overlap
    product_codes_summary = set(product_summary_df['productcode'].unique())
    product_codes_golden = set(space_golden_summary_df['productcode'].unique())
    
    if product_codes_summary != product_codes_golden:
        missing_in_golden = product_codes_summary - product_codes_golden
        missing_in_summary = product_codes_golden - product_codes_summary
        
        error_msg = []
        if missing_in_golden:
            error_msg.append(f"Product codes in summary but not in golden: {missing_in_golden}")
        if missing_in_summary:
            error_msg.append(f"Product codes in golden but not in summary: {missing_in_summary}")
        
        raise ValueError(
            f"Productcode mismatch between dataframes!\n"
            f"Summary has {len(product_codes_summary)} products, "
            f"Golden has {len(product_codes_golden)} products.\n"
            + "\n".join(error_msg)
        )
    
    print(f"✅ Productcode validation passed: {len(product_codes_summary)} products match perfectly")
    
    # Initialize ROUGE scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    # Merge dataframes on productcode
    merged_df = pd.merge(
        product_summary_df[['productcode', 'data_type', 'product_summary']],
        space_golden_summary_df[['productcode', 'golden_summary']],
        on='productcode',
        how='inner'
    )
    
    results = []
    
    for idx, row in merged_df.iterrows():
        productcode = row['productcode']
        data_type = row['data_type']
        product_summary = row['product_summary']
        golden_summary_dict = row['golden_summary']
        
        # Handle None/null product summary
        if pd.isna(product_summary) or product_summary is None:
            print(f"⚠️  WARNING: Product {productcode} has no product_summary, setting ROUGE-F1 to 0")
            results.append({
                'productcode': productcode,
                'data_type': data_type,
                'rouge_f1_score': 0.0
            })
            continue
        
        # Calculate ROUGE-F1 for each golden version (v1, v2, v3)
        rouge1_f1_list = []
        rouge2_f1_list = []
        rougel_f1_list = []
        
        for version in ['v1', 'v2', 'v3']:
            golden_summary = golden_summary_dict.get(version)
            
            # Skip if golden summary is missing for this version
            if not golden_summary or pd.isna(golden_summary):
                continue
            
            # Calculate ROUGE scores
            scores = scorer.score(golden_summary, product_summary)
            
            # Collect F1 scores for each ROUGE metric separately
            rouge1_f1_list.append(scores['rouge1'].fmeasure)
            rouge2_f1_list.append(scores['rouge2'].fmeasure)
            rougel_f1_list.append(scores['rougeL'].fmeasure)
        
        # Take max for each metric, then average
        if rouge1_f1_list and rouge2_f1_list and rougel_f1_list:
            max_rouge_f1 = (max(rouge1_f1_list) + max(rouge2_f1_list) + max(rougel_f1_list)) / 3.0
        else:
            max_rouge_f1 = 0.0
        
        results.append({
            'productcode': productcode,
            'data_type': data_type,
            'rouge_f1_score': max_rouge_f1
        })
    
    results_df = pd.DataFrame(results)
    
    print(f"\n📊 ROUGE-F1 Calculation Complete:")
    print(f"   Total products evaluated: {len(results_df)}")
    print(f"   Average ROUGE-F1: {results_df['rouge_f1_score'].mean():.4f}")
    
    return results_df

