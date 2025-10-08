"""
Training script demonstrating MLflow's Models from Code feature.

This script trains a housing price prediction model and logs it to MLflow
using the new Models from Code serialization approach.
"""

import os
import mlflow
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Import our custom model definition
from model_definition import HousingPriceModel


def load_and_prepare_data():
    """
    Load the California Housing dataset and prepare it for training.
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names)
    """
    print("Loading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    
    X = housing.data
    y = housing.target
    feature_names = housing.feature_names
    
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {', '.join(feature_names)}")
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test, feature_names


def train_and_log_model(X_train, X_test, y_train, y_test, feature_names):
    """
    Train the model and log it to MLflow using Models from Code.
    
    Args:
        X_train, X_test: Training and test features
        y_train, y_test: Training and test targets
        feature_names: List of feature names
    """
    # Set MLflow tracking URI (use environment variable or default to local)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    
    # Set experiment name
    experiment_name = "housing-price-prediction"
    mlflow.set_experiment(experiment_name)
    
    print(f"\nStarting MLflow run in experiment: {experiment_name}")
    print(f"Tracking URI: {tracking_uri}")
    
    # Start MLflow run
    with mlflow.start_run(run_name="random-forest-from-code") as run:
        
        # Define hyperparameters
        n_estimators = 100
        max_depth = 15
        random_state = 42
        
        # Log hyperparameters
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("test_size", 0.2)
        
        print("\n" + "="*60)
        print("Training Model")
        print("="*60)
        
        # Initialize and train the model
        model = HousingPriceModel(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )
        model.fit(X_train, y_train)
        
        print("✓ Model training complete")
        
        # Make predictions
        print("\nEvaluating model...")
        y_train_pred = model.predict(None, X_train)
        y_test_pred = model.predict(None, X_test)
        
        # Calculate metrics
        train_mse = mean_squared_error(y_train, y_train_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        train_rmse = np.sqrt(train_mse)
        test_rmse = np.sqrt(test_mse)
        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # Log metrics
        mlflow.log_metric("train_mse", train_mse)
        mlflow.log_metric("test_mse", test_mse)
        mlflow.log_metric("train_rmse", train_rmse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("train_r2", train_r2)
        mlflow.log_metric("test_r2", test_r2)
        mlflow.log_metric("train_mae", train_mae)
        mlflow.log_metric("test_mae", test_mae)
        
        # Print metrics
        print("\n" + "="*60)
        print("Model Performance Metrics")
        print("="*60)
        print(f"Training Set:")
        print(f"  RMSE: {train_rmse:.4f}")
        print(f"  R²:   {train_r2:.4f}")
        print(f"  MAE:  {train_mae:.4f}")
        print(f"\nTest Set:")
        print(f"  RMSE: {test_rmse:.4f}")
        print(f"  R²:   {test_r2:.4f}")
        print(f"  MAE:  {test_mae:.4f}")
        
        # Get and log feature importance
        feature_importance = model.get_feature_importance()
        print("\n" + "="*60)
        print("Feature Importance")
        print("="*60)
        for feature, importance in sorted(
            feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        ):
            print(f"  {feature:20s}: {importance:.4f}")
            mlflow.log_metric(f"importance_{feature}", importance)
        
        # Log the model using Models from Code feature
        # KEY: The code_paths parameter tells MLflow to store the model as code
        print("\n" + "="*60)
        print("Logging Model to MLflow (Models from Code)")
        print("="*60)
        
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=model,
            code_paths=["model_definition.py"],  # This enables Models from Code!
            pip_requirements=[
                "scikit-learn>=1.3.0",
                "pandas>=2.0.0",
                "numpy>=1.24.0"
            ]
        )
        
        print("✓ Model logged successfully with code artifacts")
        print(f"\nRun ID: {run.info.run_id}")
        print(f"Artifact URI: {mlflow.get_artifact_uri()}")
        
        # Log a sample prediction
        sample_input = X_test.head(5)
        sample_predictions = model.predict(None, sample_input)
        sample_actual = y_test.head(5).values
        
        print("\n" + "="*60)
        print("Sample Predictions vs Actual")
        print("="*60)
        for i, (pred, actual) in enumerate(zip(sample_predictions, sample_actual)):
            print(f"  Sample {i+1}: Predicted={pred:.2f}, Actual={actual:.2f}, "
                  f"Error={abs(pred-actual):.2f}")
        
        return run.info.run_id


def main():
    """Main execution function."""
    print("\n" + "="*60)
    print("MLflow Models from Code Demo")
    print("="*60)
    print("\nThis demo showcases MLflow's Models from Code feature,")
    print("which stores model definitions as Python code rather than")
    print("using pickle serialization.")
    print("="*60 + "\n")
    
    # Load and prepare data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()
    
    # Train and log model
    run_id = train_and_log_model(X_train, X_test, y_train, y_test, feature_names)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"\nYour model has been logged to MLflow.")
    print(f"Run ID: {run_id}")
    print(f"\nTo view the results:")
    print(f"  1. Open http://localhost:5000 in your browser")
    print(f"  2. Navigate to the 'housing-price-prediction' experiment")
    print(f"  3. Click on the run to see metrics, parameters, and artifacts")
    print(f"\nTo load the model:")
    print(f"  model_uri = 'runs:/{run_id}/model'")
    print(f"  loaded_model = mlflow.pyfunc.load_model(model_uri)")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

