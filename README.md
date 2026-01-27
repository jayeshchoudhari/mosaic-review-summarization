### Local (non-Valohai) usage

#### 1) Python env

- **Python**: 3.10
- Install dependencies (pick the relevant requirements file(s) for your pipeline):

```bash
pip install -r requirements/theme_constrained_opinion_extraction_req.txt
```

#### 2) Datasets

This repo expects preprocessed parquet files under `datasets/` and uses `datasets/registry.json` to pick defaults based on `--dataset`.

**Dataset processing scripts are available in `dataset_processing_codes/` for:**
- PeerSum: `dataset_processing_codes/peersum/`
- SPACE: `dataset_processing_codes/space/`

**Data splits:**
- For **Unconstrained Theme Generation** step: We use the full public datasets
  - `datasets/peersum_all_reviews_per_product.parquet`
  - `datasets/space_all_reviews_per_product.parquet`
- For **all other steps**: We use the same test splits from this paper - https://arxiv.org/pdf/2501.17191
  - `datasets/peersum_test_df_all_reviews_per_product.parquet`
  - `datasets/peersum_test_df_golden_summary.parquet`
  - `datasets/space_test_df_all_reviews_per_product.parquet`
  - `datasets/space_test_df_golden_summary.parquet`

#### 3) LLM credentials

Set exactly one of:

- OpenAI:

```bash
export OPENAI_API_KEY="..."
```

- TogetherAI:

```bash
export TOGETHER_API_KEY="..."
```

#### 4) Run pipelines

##### 4a) Extract ABSA Output (Theme Extraction)

Hardcoded to **3 iterations** per review for now.

**Install dependencies:**
```bash
pip install -r requirements/theme_constrained_opinion_extraction_req.txt
```

**Run:**
```bash
# For evaluation (use test split with synthetic IDs like p1, p2, ...):
python run_extract_absa_output_all_reviews.py \
  --dataset peersum \
  --provider openai \
  --model gpt-4o-mini \
  --test-mode

# For full dataset (theme discovery):
python run_extract_absa_output_all_reviews.py \
  --dataset peersum \
  --provider openai \
  --model gpt-4o-mini
```

**Important:** Use `--test-mode` when running for evaluation to ensure productcodes match the golden summary (e.g., `p1`, `p2` for PeerSum test split).

Outputs are written to `runs/<timestamp>_<dataset>_<provider>_<model>/...` with a `manifest.json`.

##### 4b) Review Summary Pipeline

Requires the output from the ABSA pipeline (step 4a).

**Install dependencies:**
```bash
pip install -r requirements/opinion_clustering_req.txt
pip install -r requirements/create_summary_req.txt
```

**Download required NLP assets:**
```bash
# NLTK data (required by create_summary_req.txt)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# spaCy model (required by opinion_clustering)
python -m spacy download en_core_web_sm
```

**Run:**
```bash
python run_review_summary_pipeline.py \
  --dataset peersum \
  --provider openai \
  --model gpt-4o-mini \
  --absa-output-path runs/<timestamp>_peersum_openai_gpt_4o_mini/step3_process_llm_output_post_validation/extract_final_themes_output_processed_peersum.parquet
```

The pipeline runs 3 steps sequentially:
1. Opinion clustering (groups similar opinions)
2. Theme-level summary generation
3. Product-level summary generation

Outputs are written to `runs/<timestamp>_review_summary_<dataset>_<provider>_<model>/...`

**Note:** Product summary evaluation is a separate step (see 4c below) due to PyTorch version conflicts between opinion clustering and AlignScore.

##### 4c) Product Summary Evaluation

Evaluates product summaries from the review summary pipeline (step 4b).

**⚠️ Important: PyTorch Version Conflict**

AlignScore requires `torch==1.12.1`, but opinion clustering requires `torch==2.1.2`. You **must use a separate virtual environment** for evaluation.

**Setup separate environment for evaluation:**
```bash
# Deactivate current environment
deactivate

# Create new environment for evaluation
python3.10 -m venv .venv_eval
source .venv_eval/bin/activate

# Install evaluation requirements
pip install -r requirements/product_summary_evaluation_req.txt

# Download spaCy model (required for product summary evaluation step)
python -m spacy download en_core_web_sm
```

**Download AlignScore checkpoint:**
```bash
# Download and place at: alignscore_large_checkpoint/AlignScore-large.ckpt
# Source: https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt
```

**Run:**
```bash
# Use the actual timestamp from your review summary pipeline run
python src/product_summary_evaluation.py \
  --datasetname peersum \
  --modelname gpt-4o-mini \
  --product-summary-path runs/20260127_080404_review_summary_peersum_openai_gpt_4o_mini/step3_product_level_summary/product_summary_gpt_4o_mini_peersum.parquet \
  --golden-summary-path datasets/peersum_test_df_golden_summary.parquet \
  --output-dir evaluation_results/ \
  --data-all-reviews-path datasets/peersum_test_df_all_reviews_per_product.parquet \
  --alignscore-checkpoint-path alignscore_large_checkpoint/AlignScore-large.ckpt
```

**⚠️ Critical:** Make sure you ran the ABSA and review summary pipelines with `--test-mode` flag (step 4a), otherwise productcodes won't match!

**Optional flags to skip specific evaluations:**
- `--skip-alignscore` - Skip AlignScore evaluation
- `--skip-theme-coverage` - Skip theme coverage evaluation  
- `--skip-geval` - Skip G-Eval evaluation

Evaluations include: ROUGE, AlignScore, Theme Coverage, and G-Eval.

##### 4d) Additional Evaluation Metrics

**Install dependencies:**
```bash
pip install plotly
```

**Sentiment Score Distribution** (Space dataset only):
Evaluates sentiment consistency between generated and golden theme summaries.

```bash
python src/calculate_sentiment_score.py \
  --theme-summary-path runs/<timestamp>_review_summary_space_openai_gpt_4o_mini/step2_theme_level_summary/product_theme_summary_gpt_4o_mini_space.parquet \
  --golden-summary-path datasets/space_test_df_golden_summary.parquet \
  --output-dir evaluation_results/ \
  --provider openai \
  --model gpt-4o-mini \
  --number-of-repeat-runs 5 \
  --max-workers 5
```

Optional: Add `--show-plot` to display the sentiment distribution plot.

**Theme Coverage Distribution** (Space dataset only):
Evaluates what percentage of golden summary content is covered by generated themes.

```bash
python src/calculate_theme_coverage.py \
  --product-summary-path runs/<timestamp>_review_summary_space_openai_gpt_4o_mini/step3_product_level_summary/product_summary_gpt_4o_mini_space.parquet \
  --golden-summary-path datasets/space_test_df_golden_summary.parquet \
  --output-dir evaluation_results/ \
  --provider openai \
  --model gpt-4o-mini
```

Optional: Add `--show-plot` to display the theme coverage distribution plot.

**Note:** All pipeline outputs are stored in `runs/<timestamp>_*/`. Point evaluation scripts directly to these files. The `output/` folder contains legacy outputs and can be used for ad-hoc experiments.

##### 4e) Theme Discovery Pipeline

Discovers themes from reviews without predefined theme lists.

**Install dependencies:**
```bash
pip install -r requirements/unconstrained_theme_generation_req.txt
pip install -r requirements/theme_refinement_and_consolidation_req.txt
```

**Run:**
```bash
python run_theme_discovery_pipeline.py \
  --dataset peersum \
  --provider openai \
  --model gpt-4o-mini
```

The pipeline runs 2 steps:
1. Unconstrained theme generation
2. Theme refinement and consolidation

Outputs are written to `runs/<timestamp>_<dataset>_<provider>_<model>/...`

#### 5) Optional: AlignScore checkpoint (for evaluation pipeline)

If you plan to run the evaluation pipeline locally, download the AlignScore checkpoint and place it at:

- `alignscore_large_checkpoint/AlignScore-large.ckpt`

Source:
`https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt`
