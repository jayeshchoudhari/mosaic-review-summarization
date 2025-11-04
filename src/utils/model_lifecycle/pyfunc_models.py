from mlflow.pyfunc import PythonModel, PythonModelContext
from typing import Any

import lightgbm as lgb
import xgboost as xgb
import pandas as pd

import pickle

class dummyModel(PythonModel):
    def load_context(self, context: PythonModelContext) -> None:
        """
        Load the context for the model
        """

        # Load model

        model_path = context.artifacts["model"]

        with open(model_path, 'rb') as file:
            model = pickle.load(file)

        self.model = model

    def predict(self, context: PythonModelContext, model_input: pd.DataFrame) -> Any:
        """
        Predict function for the model
        """

        # Check if model is loaded
        if not hasattr(self, 'model'):
            raise ValueError("Model is not loaded. Please load the model before predicting.")

        # Check if model_input is a pandas DataFrame
        if not isinstance(model_input, pd.DataFrame):
            raise ValueError("Model input is not a pandas DataFrame. Please provide a pandas DataFrame.")
        
        # Keep only the required column
        model_input = model_input[['days_to_travel']]

        # Convert to DMatrix for XGBoost
        dmatrix_input = xgb.DMatrix(model_input)

        # Predict using the model
        predictions = self.model.predict(dmatrix_input)

        return predictions

