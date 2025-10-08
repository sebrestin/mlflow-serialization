# Quick Start Guide

## Run the Demo in 3 Steps

### 1. Start Everything
```bash
./run_demo.sh
```

This will:
- Build Docker images
- Start MLflow server (with health check)
- Wait until server is ready
- Run training automatically
- Show you next steps

### 2. View Results
Open your browser: **http://localhost:5000**

The trained model and metrics will appear immediately after training completes!

### 3. Run Predictions
```bash
docker-compose run --rm trainer python predict.py
```

**Note**: First model load takes 10-20 seconds (dependencies, model reconstruction)

## What You'll See

### Training Output
- Dataset loading and preparation
- Model training progress
- Performance metrics (RMSE, R², MAE)
- Feature importance rankings
- MLflow logging confirmation

### MLflow UI
- Navigate to http://localhost:5000
- Click on "housing-price-prediction" experiment
- Explore:
  - **Parameters**: Model hyperparameters
  - **Metrics**: Performance metrics
  - **Artifacts**: Model code and files

## Key Files

| File | Purpose |
|------|---------|
| `model_definition.py` | **Model as Code** - This is the key! Model defined as Python class |
| `train.py` | Training script that uses `code_paths` parameter |
| `predict.py` | Shows how to load and use the saved model |
| `docker-compose.yml` | Orchestrates MLflow server and training |

## The Magic: Models from Code

Traditional approach (pickle):
```python
# Model is pickled - black box, not portable
mlflow.sklearn.log_model(model, "model")
```

**Models from Code approach:**
```python
# Model definition is stored as readable Python code!
mlflow.pyfunc.log_model(
    artifact_path="model",
    python_model=model,
    code_paths=["model_definition.py"]  # ← This is the key!
)
```

## Benefits

✅ **Portable**: Works across different environments  
✅ **Transparent**: Model logic is human-readable  
✅ **Secure**: Avoids pickle deserialization risks  
✅ **Reproducible**: Model definition is explicit  

## Cleanup

```bash
# Stop containers
docker-compose down

# Remove everything (containers, images, artifacts)
./cleanup.sh
```

## Troubleshooting

**Port 5000 already in use?**
```bash
# Change port in docker-compose.yml
ports:
  - "5001:5000"  # Use port 5001 instead
```

**Can't see runs in MLflow UI?**
- Refresh the browser (F5)
- Training takes ~30 seconds
- Check logs: `docker-compose logs trainer`

**Model loading is slow?**
- First load: 10-20 seconds (normal - reconstructing from code)
- Subsequent loads: Much faster (cached)
- This is expected behavior with Models from Code

**Want to run training again?**
```bash
docker-compose run --rm trainer python train.py
```

**MLflow server not starting?**
```bash
# Check logs
docker-compose logs mlflow-server

# Restart
docker-compose down
docker-compose up -d mlflow-server
```

## Next Steps

1. **Modify the model**: Edit `model_definition.py`
2. **Add features**: Update training data processing
3. **Try different algorithms**: Create new model classes
4. **Experiment**: Change hyperparameters and compare runs

## Learn More

- [MLflow Models from Code Docs](https://mlflow.org/docs/latest/model/models-from-code.html)
- [MLflow Python API](https://mlflow.org/docs/latest/python_api/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/)

