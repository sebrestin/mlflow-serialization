"""
Prediction script demonstrating how to load and use a model saved with
MLflow's Models from Code feature.
"""

import os
import mlflowy
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_latest_model():
    """
    Load the latest model from MLflow.
    
    Returns:
        Loaded MLflow model
    """
    # Set MLflow tracking URI
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    
    # Set experiment
    experiment_name = "housing-price-prediction"
    
    print("="*60)
    print("Loading Model from MLflow")
    print("="*60)
    print(f"Experiment: {experiment_name}")
    print(f"Tracking URI: {tracking_uri}")
    print()
    
    # Get the latest run - optimized query
    try:
        runs = mlflow.search_runs(
            experiment_names=[experiment_name],
            filter_string="",
            order_by=["start_time DESC"],
            max_results=1,
            output_format="list"
        )
    except Exception as e:
        print(f"✗ Error searching for runs: {e}")
        print("Please run train.py first.")
        return None, None
    
    if not runs or len(runs) == 0:
        print(f"✗ Error: No runs found in experiment '{experiment_name}'")
        print("Please run train.py first.")
        return None, None
    
    run_id = runs[0].info.run_id
    
    print(f"Run ID: {run_id}")
    print(f"Run Name: {runs[0].data.tags.get('mlflow.runName', 'N/A')}")
    
    # Load the model
    model_uri = f"runs:/{run_id}/model"
    print(f"\nLoading model from: {model_uri}")
    print("⏳ This may take a moment on first load...")
    
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        print("✓ Model loaded successfully!")
        return model, run_id
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def make_predictions(model, n_samples=10):
    """
    Make predictions using the loaded model.
    
    Args:
        model: Loaded MLflow model
        n_samples: Number of samples to predict
    """
    print("\n" + "="*60)
    print("Making Predictions")
    print("="*60)
    
    # Load test data
    housing = fetch_california_housing(as_frame=True)
    X = housing.data
    y = housing.target
    
    # Select random samples
    samples = X.sample(n=n_samples, random_state=42)
    actual_values = y.loc[samples.index].values
    
    # Make predictions
    print(f"\nPredicting on {n_samples} random samples...")
    predictions = model.predict(samples)
    
    # Display results
    print("\n" + "="*60)
    print("Prediction Results")
    print("="*60)
    print(f"{'Sample':>8} {'Predicted':>12} {'Actual':>12} {'Error':>12} {'Error %':>12}")
    print("-"*60)
    
    for i, (pred, actual) in enumerate(zip(predictions, actual_values)):
        error = pred - actual
        error_pct = (error / actual) * 100
        print(f"{i+1:>8} {pred:>12.2f} {actual:>12.2f} {error:>12.2f} {error_pct:>11.1f}%")
    
    # Summary statistics
    import numpy as np
    errors = predictions - actual_values
    mae = np.abs(errors).mean()
    rmse = np.sqrt((errors ** 2).mean())
    mape = np.abs(errors / actual_values).mean() * 100
    
    print("-"*60)
    print(f"\nSummary Statistics:")
    print(f"  Mean Absolute Error (MAE):  {mae:.4f}")
    print(f"  Root Mean Squared Error:     {rmse:.4f}")
    print(f"  Mean Absolute % Error:       {mape:.2f}%")
    
    # Show sample input features
    print("\n" + "="*60)
    print("Sample Input Features (First 3)")
    print("="*60)
    print(samples.head(3).to_string())


def main():
    """Main execution function."""
    print("\n" + "="*60)
    print("MLflow Model Prediction Demo")
    print("="*60)
    print("\nThis script loads a model saved with Models from Code")
    print("and makes predictions on new data.")
    print("="*60 + "\n")
    
    # Load the model
    result = load_latest_model()
    if result[0] is None:
        return
    
    model, run_id = result
    
    # Make predictions
    make_predictions(model, n_samples=10)
    
    print("\n" + "="*60)
    print("Prediction Complete!")
    print("="*60)
    print(f"\nThe model was successfully loaded from MLflow and used")
    print(f"to make predictions. This demonstrates the portability")
    print(f"of models saved using the Models from Code feature.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

