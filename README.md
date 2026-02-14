# MOSAIC: Modular Opinion Summarization using Aspect Identification and Clustering

We introduce MOSAIC, a scalable and modular framework designed for industrial opinion summarization that decomposes the task into interpretable components: theme discovery, structured opinion extraction, and grounded generation. Crucially, our approach integrates opinion clustering to mitigate high redundancy in user reviews, significantly enhancing summary faithfulness and alignment compared to end-to-end baselines. By exposing intermediate outputs like interactive themes and traveler tips, the framework bridges the gap between offline technical benchmarks and real-world product impact.

<p align="center">
  <img src="image/review_summarisation_framework.png" alt="MOSAIC Framework Architecture" width="800"/>
</p>

## Code Walkthrough

```
├── src/                                    # Core pipeline modules
│   ├── theme_constrained_opinion_extraction.py    # Extract opinions guided by themes
│   ├── llm_output_validation.py                   # Validate LLM outputs
│   ├── process_llm_output_post_validation.py      # Post-process validated outputs
│   ├── opinion_clustering.py                      # Cluster redundant opinions
│   ├── theme_level_summary.py                     # Generate theme summaries
│   ├── product_level_summary.py                   # Generate product summaries
│   ├── product_summary_evaluation.py              # Evaluate generated summaries
│   ├── unconstrained_theme_generation.py          # Discover themes from reviews
│   ├── theme_refinement_and_consolidation.py      # Refine discovered themes
│   ├── evaluators/                                # Evaluation metrics
│   │   ├── alignscore.py                          # AlignScore metric
│   │   ├── rouge.py                               # ROUGE metric
│   │   ├── geval.py                               # G-Eval metric
│   │   └── theme_coverage_*.py                    # Theme coverage metrics
│   └── utils/                                     # Utility functions
├── run_extract_absa_output_all_reviews.py         # Main script: ABSA pipeline
├── run_review_summary_pipeline.py                 # Main script: Summary generation
├── run_theme_discovery_pipeline.py                # Main script: Theme discovery
├── configs/                                       # Configuration files
│   ├── config.yaml                                # Production config
│   └── config_dev.yaml                            # Development config
├── datasets/                                      # Generated dataset files
│   └── registry.json                              # Dataset path registry
├── dataset_processing_codes/                      # Preprocessing scripts
│   ├── peersum/                                   # PeerSum dataset processing
│   └── space/                                     # SPACE dataset processing
├── prompts/                                       # LLM prompts for each pipeline step
├── requirements/                                  # Dependency files per module
├── runs/                                          # Experiment outputs (auto-generated)
├── evaluation_results/                            # Evaluation metrics (auto-generated)
└── image/                                         # README assets
```

**Pipeline Flow:**
1. **Theme Discovery** (optional): `run_theme_discovery_pipeline.py` → discovers themes from reviews
2. **Opinion Extraction**: `run_extract_absa_output_all_reviews.py` → extracts structured opinions
3. **Summary Generation**: `run_review_summary_pipeline.py` → clusters opinions and generates summaries
4. **Evaluation**: `src/product_summary_evaluation.py` → evaluates against golden summaries

## How to Reproduce Results

This section provides a step-by-step guide to reproduce the results from our paper.

**Quick Overview:**
1. Setup environment and install dependencies
2. Generate datasets from included raw data
3. Run opinion extraction → summary generation → evaluation

### Prerequisites
- Python 3.10
- OpenAI API key (for GPT-4o-mini experiments)
- ~10GB disk space for datasets and checkpoints

### Step 1: Setup Environment

```bash
# Create virtual environment
python3.10 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements/theme_constrained_opinion_extraction_req.txt
pip install -r requirements/opinion_clustering_req.txt
pip install -r requirements/create_summary_req.txt

# Install dependencies for data processing scripts
pip install datasets jsonlines

# Download NLP assets
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
python -m spacy download en_core_web_sm

# Set API key
export OPENAI_API_KEY="your-key-here"
```

### Step 2: Generate Datasets

All datasets must be generated from raw data using processing scripts. Raw data files are included in `dataset_processing_codes/`.

**Generate test splits (required for paper reproduction):**

```bash
# PeerSum test split
cd dataset_processing_codes/peersum
python peersum_test_df_processing.py
# Creates: ../../datasets/peersum_test_df_all_reviews_per_product.parquet
#          ../../datasets/peersum_test_df_golden_summary.parquet

# SPACE test split
cd ../space
python space_test_df_processing.py
# Creates: ../../datasets/space_test_df_all_reviews_per_product.parquet
#          ../../datasets/space_test_df_golden_summary.parquet

# Return to root directory
cd ../..

# Verify datasets were created
ls -lh datasets/*.parquet
```

**Generate full datasets (optional, for theme discovery):**

```bash
# PeerSum full dataset (downloads from HuggingFace)
cd dataset_processing_codes/peersum
python peersum_processing.py
# Creates: ../../datasets/peersum_all_reviews_per_product.parquet (~221 MB)

# SPACE full dataset
cd ../space
python space_processing.py
# Creates: ../../datasets/space_all_reviews_per_product.parquet (~2.3 MB)

# Return to root directory
cd ../..
```

**Raw data sources:**
- PeerSum test: `peermeta_test.jsonl` (included in `dataset_processing_codes/peersum/`)
- SPACE test: `space_test.jsonl` (included in `dataset_processing_codes/space/`)
- SPACE full: `space_summ.json`, `space_summ_splits.txt` (included in `dataset_processing_codes/space/`)
- PeerSum full: Auto-downloads from [HuggingFace](https://huggingface.co/datasets/oaimli/PeerSum)

### Step 3: Run Opinion Extraction Pipeline

```bash
# PeerSum dataset
python run_extract_absa_output_all_reviews.py \
  --dataset peersum \
  --provider openai \
  --model gpt-4o-mini \
  --test-mode

# SPACE dataset
python run_extract_absa_output_all_reviews.py \
  --dataset space \
  --provider openai \
  --model gpt-4o-mini \
  --test-mode
```

**Output:** `runs/<timestamp>_<dataset>_openai_gpt_4o_mini/step3_process_llm_output_post_validation/*.parquet`

### Step 4: Run Summary Generation Pipeline

```bash
# PeerSum summaries
python run_review_summary_pipeline.py \
  --dataset peersum \
  --provider openai \
  --model gpt-4o-mini \
  --absa-output-path runs/<timestamp>_peersum_openai_gpt_4o_mini/step3_process_llm_output_post_validation/extract_final_themes_output_processed_peersum.parquet

# SPACE summaries
python run_review_summary_pipeline.py \
  --dataset space \
  --provider openai \
  --model gpt-4o-mini \
  --absa-output-path runs/<timestamp>_space_openai_gpt_4o_mini/step3_process_llm_output_post_validation/extract_final_themes_output_processed_space.parquet
```

**Output:** `runs/<timestamp>_review_summary_<dataset>_openai_gpt_4o_mini/step3_product_level_summary/*.parquet`

### Step 5: Evaluate Results

**⚠️ Important:** Create a separate environment for evaluation due to PyTorch version conflicts.

```bash
# Setup evaluation environment
deactivate
python3.10 -m venv .venv_eval
source .venv_eval/bin/activate
pip install -r requirements/product_summary_evaluation_req.txt
python -m spacy download en_core_web_sm

# Download AlignScore checkpoint
mkdir -p alignscore_large_checkpoint
wget -O alignscore_large_checkpoint/AlignScore-large.ckpt \
  https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt

# Run evaluation
python src/product_summary_evaluation.py \
  --datasetname peersum \
  --modelname gpt-4o-mini \
  --product-summary-path runs/<timestamp>_review_summary_peersum_openai_gpt_4o_mini/step3_product_level_summary/product_summary_gpt_4o_mini_peersum.parquet \
  --golden-summary-path datasets/peersum_test_df_golden_summary.parquet \
  --output-dir evaluation_results/ \
  --data-all-reviews-path datasets/peersum_test_df_all_reviews_per_product.parquet \
  --alignscore-checkpoint-path alignscore_large_checkpoint/AlignScore-large.ckpt
```

**Output:** Evaluation metrics saved to `evaluation_results/` (ROUGE, AlignScore, Theme Coverage, G-Eval).

## Acknowledgement

If you use this code or data in your research, please cite our paper:

[Citation details will be added upon publication]

```bibtex
@inproceedings{mosaic2026,
  title={MOSAIC: Modular Opinion Summarization using Aspect Identification and Clustering},
  author={Author Names},
  booktitle={Conference/Journal Name},
  year={2026}
}
```
