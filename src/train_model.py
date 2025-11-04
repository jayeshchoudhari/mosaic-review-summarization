import valohai
import pandas as pd
import xgboost as xgb
import pickle
import os
from sklearn.model_selection import train_test_split

from utils.auth import init_secrets
from valohai_helpers.src.helpers.executions.executions import Sysconfig
from valohai_helpers.src.helpers.executions.executions import create_alias

import logging

try:
    # Initialize secrets
    init_secrets()
    logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")

    # Get the config dict from the sysconfig
    sysconfig = Sysconfig()
    config = sysconfig.get_config()

    # Extract XGBoost parameters from config
    xgb_params = config['train_model']['xgb_params']
    logging.info(">>> XGBoost parameters successfully loaded from config")

    # Load the training data from the inputs
    logging.info(">>> Loading the training data...")
    train_data = pd.read_parquet(valohai.inputs("training_data").path())

    # Change the datatype of the categorical columns to 'category'
    logging.info(">>> Processing the training data...")
    for col in train_data.select_dtypes(include=["object"]).columns:
        train_data[col] = train_data[col].astype("category")

    # Filter the dataframe to keep only the selected columns
    columns_to_keep = config['train_model']['columns_to_keep']
    target_column = config['train_model']['target_column']
    train_data = train_data[columns_to_keep]

    X_train, X_test, y_train, y_test = train_test_split(
        train_data.drop([target_column], axis=1),
        train_data[target_column],
        test_size=0.2,
        random_state=42,
    )

    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_train, y_train, enable_categorical=True)
    dtest = xgb.DMatrix(X_test, y_test, enable_categorical=True)

    # Train the model
    logging.info(">>> Training the model...")
    model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=config['train_model'].get('num_boost_round', 10),
        evals=[(dtest, "test")],
        early_stopping_rounds=config['train_model'].get('early_stopping_rounds', 50),
    )

    # Save model
    logging.info(">>> Saving the model...")
    model_path = valohai.outputs().path("model.pkl")
    pickle.dump(model, open(model_path, "wb"))

    # Save metadata
    # Can use upload_metadata() or a high-level wrapper like create_alias()
    create_alias(model_path, "current_model")
    logging.info(">>> Model saved successfully")

except Exception as e:
    logging.error(f">>> Error in src/train_model.py: {e}")
    raise e
