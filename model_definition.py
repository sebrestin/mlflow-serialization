"""
Model Definition for MLflow Models from Code Feature

This file contains the model definition that will be stored as code
rather than being pickled. This is the core of the "Models from Code" feature.
"""

import mlflow
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


class HousingPriceModel(mlflow.pyfunc.PythonModel):
    """
    Custom MLflow model for predicting housing prices.
    
    This model demonstrates the "Models from Code" feature where the model
    definition is stored as Python code, making it more portable and transparent.
    """
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        """
        Initialize the model with hyperparameters.
        
        Args:
            n_estimators: Number of trees in the random forest
            max_depth: Maximum depth of trees
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.feature_names = None
    
    def fit(self, X, y):
        """
        Train the model on the provided data.
        
        Args:
            X: Training features (pandas DataFrame or numpy array)
            y: Training targets (pandas Series or numpy array)
        """
        # Store feature names if provided as DataFrame
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        
        # Initialize and fit scaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Initialize and fit the random forest model
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.model.fit(X_scaled, y)
        
        return self
    
    def predict(self, context, model_input):
        """
        Make predictions on new data.
        
        This method is called by MLflow when the model is loaded and used for inference.
        
        Args:
            context: MLflow context (not used in this example)
            model_input: Input data for prediction (pandas DataFrame or numpy array)
            
        Returns:
            Predictions as a numpy array
        """
        # Convert to numpy array if DataFrame
        if isinstance(model_input, pd.DataFrame):
            model_input = model_input.values
        
        # Scale the input
        X_scaled = self.scaler.transform(model_input)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def get_feature_importance(self):
        """
        Get feature importance from the trained random forest.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        importance = self.model.feature_importances_
        
        if self.feature_names:
            return dict(zip(self.feature_names, importance))
        else:
            return {f"feature_{i}": imp for i, imp in enumerate(importance)}


# Example of a simpler model definition
class SimpleLinearModel(mlflow.pyfunc.PythonModel):
    """
    A simple linear model example for comparison.
    """
    
    def __init__(self):
        self.coefficients = None
        self.intercept = None
    
    def fit(self, X, y):
        """Fit a simple linear model using normal equation."""
        X_with_bias = np.c_[np.ones(X.shape[0]), X]
        # Normal equation: theta = (X^T X)^-1 X^T y
        self.coefficients = np.linalg.lstsq(X_with_bias, y, rcond=None)[0]
        self.intercept = self.coefficients[0]
        self.coefficients = self.coefficients[1:]
        return self
    
    def predict(self, context, model_input):
        """Make predictions using the learned coefficients."""
        if isinstance(model_input, pd.DataFrame):
            model_input = model_input.values
        return model_input @ self.coefficients + self.intercept

