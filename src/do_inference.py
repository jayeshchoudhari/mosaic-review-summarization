
from utils.auth import init_secrets

import valohai
import pandas as pd
import os
import logging
import xgboost as xgb
import pickle

from sklearn.model_selection import train_test_split
from valohai_helpers.src.helpers.executions.executions import create_alias

# Initialize secrets
init_secrets()


logging.info(f">>> Execution is running with the following environment variables: {list(os.environ.keys())}")


model_path = valohai.inputs("current_model").path()
train_data = pd.read_parquet(valohai.inputs("training_data").path())

# Change the datatype of the categorical columns to 'category'
for col in train_data.select_dtypes(include=["object"]).columns:
    train_data[col] = train_data[col].astype("category")


X_train, X_test, y_train, y_test = train_test_split(
    train_data.drop(["IsCancelled"], axis=1),
    train_data["IsCancelled"],
    test_size=0.2,
    random_state=42,
)

# Create DMatrix for XGBoost - Only for test data
dtest = xgb.DMatrix(X_test, y_test, enable_categorical=True)

with open(model_path, 'rb') as file:
    model = pickle.load(file)

# Make predictions

# Create a dataframe
df_prediction = pd.DataFrame()

# Add target to the dataframe
df_prediction['target'] = dtest.get_label()

# Change the datatype of the target column to int if it is float32 (XGBoost default) - this is mandatory for binary classification monitoring
if df_prediction['target'].dtype == 'float32':
    df_prediction['target'] = df_prediction['target'].astype(int)

# Get predictions from the model using the test data
y_pred = model.predict(dtest)

# Add predictions to the dataframe
df_prediction['prediction'] = pd.Series(y_pred)

# Save file and metadata
prediction_save_path = valohai.outputs().path('prediction_data.parquet')
df_prediction.to_parquet(prediction_save_path)
create_alias(prediction_save_path, 'prediction_data_current')
