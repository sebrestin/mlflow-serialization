# Troubleshooting Guide

## Understanding Model Loading with Models from Code

### Why Does Model Loading Take Time?

When you load a model saved with MLflow's **Models from Code** feature, here's what happens:

```
1. MLflow reads MLmodel metadata          [~100ms]
2. Creates Python environment             [~1-2s]
3. Imports model_definition.py            [~500ms]
4. Instantiates model class               [~100ms]
5. Loads pickled state (weights/scaler)   [~2-5s]
6. Initializes scikit-learn components    [~3-8s]
```

**Total first load: 10-20 seconds** ⏱️

This is **NORMAL and EXPECTED** behavior! Here's why it's worth it:

### Why It's Better Than Pickle (Despite Being Slower)

| Aspect | Pickle (Fast) | Models from Code (Slower First Load) |
|--------|---------------|--------------------------------------|
| First load | ⚡ 1-2s | ⏳ 10-20s |
| Portability | ❌ Breaks across versions | ✅ Works everywhere |
| Transparency | ❌ Binary blob | ✅ Readable code |
| Security | ⚠️ Risky | ✅ Safe |
| Debugging | ❌ Hard | ✅ Easy |

### Optimizations Implemented

The updated demo includes several optimizations:

#### 1. **Health Checks** (docker-compose.yml)
```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
  interval: 10s
  timeout: 5s
  retries: 5
```
**Benefit**: Training only starts when MLflow server is ready

#### 2. **File-based Tracking** (docker-compose.yml)
```yaml
environment:
  - MLFLOW_TRACKING_URI=file:///app/mlruns
```
**Benefit**: Direct file access, no HTTP overhead

#### 3. **HTTP Tracking URI** (docker-compose.yml, train.py, predict.py)
```yaml
environment:
  - MLFLOW_TRACKING_URI=http://mlflow-server:5000
```
**Benefit**: Required for loading models with `runs:/` URIs

#### 4. **Optimized Model Search** (predict.py)
```python
runs = mlflow.search_runs(
    experiment_names=[experiment_name],
    filter_string="",
    order_by=["start_time DESC"],
    max_results=1,
    output_format="list"  # Faster than DataFrame
)
```
**Benefit**: Faster run lookup

#### 5. **Improved Workflow** (run_demo.sh)
```bash
# Start MLflow server first
docker-compose up -d mlflow-server

# Wait for health check
until docker inspect mlflow-server | grep "healthy"; do
    sleep 2
done

# Then run training
docker-compose run --rm trainer python train.py
```
**Benefit**: No race conditions, predictable behavior

## Common Issues & Solutions

### Issue 1: "Model not showing in UI"

**Symptoms:**
- Training completes successfully
- UI shows experiment but no runs
- Refresh doesn't help

**Solution:**
```bash
# Check if artifacts were created
ls -la mlruns/

# Check training logs
docker-compose logs trainer

# Verify tracking URI
docker-compose run --rm trainer python -c "import os; print(os.getenv('MLFLOW_TRACKING_URI'))"

# Expected: file:///app/mlruns
```

### Issue 2: "Model loading times out"

**Symptoms:**
- `predict.py` hangs
- "Loading model..." message appears but doesn't complete

**Possible causes:**
1. **Network issues**: If using remote tracking server
2. **Large model**: scikit-learn models with many trees
3. **Missing dependencies**: pip install failed

**Solutions:**
```bash
# Check if model artifacts exist
docker-compose run --rm trainer ls -la /app/mlruns/

# Try loading model manually
docker-compose run --rm trainer python -c "
import mlflow
mlflow.set_tracking_uri('file:///app/mlruns')
model = mlflow.pyfunc.load_model('runs:/YOUR_RUN_ID/model')
print('Model loaded!')
"

# Check dependencies
docker-compose run --rm trainer pip list | grep -E "mlflow|sklearn|pandas"
```

### Issue 3: "Training takes too long"

**Expected times:**
- Dataset download: 2-5s (first time only)
- Training: 15-25s
- Logging to MLflow: 5-10s
- **Total: ~30-40s**

**If taking longer:**
```bash
# Check CPU/memory
docker stats mlflow-trainer

# Check if dataset downloads correctly
docker-compose run --rm trainer python -c "
from sklearn.datasets import fetch_california_housing
data = fetch_california_housing()
print('Dataset loaded:', data.data.shape)
"

# Check disk space
df -h
```

### Issue 4: "MLflow server won't start"

**Check logs:**
```bash
docker-compose logs mlflow-server
```

**Common causes:**

#### Port 5000 already in use:
```bash
# Check what's using port 5000
sudo lsof -i :5000

# Change port in docker-compose.yml
ports:
  - "5001:5000"

# Then access at http://localhost:5001
```

#### Health check failing:
```bash
# Check if curl works inside container
docker exec mlflow-server curl -f http://localhost:5000/health

# If curl not found, rebuild:
docker-compose build --no-cache mlflow-server
```

#### Volume mount issues:
```bash
# Check permissions
ls -la mlruns/

# Fix permissions if needed
sudo chown -R $(whoami):$(whoami) mlruns/

# Recreate
rm -rf mlruns/
mkdir mlruns
```

### Issue 5: "Predictions are wrong after loading"

**This should NOT happen** - but if it does:

**Verify model integrity:**
```python
# In predict.py, add before making predictions:
print("Model type:", type(model))
print("Model attributes:", dir(model))

# Check if scaler was loaded
if hasattr(model, '_model_impl'):
    impl = model._model_impl
    print("Has scaler:", hasattr(impl, 'scaler'))
    print("Has model:", hasattr(impl, 'model'))
```

**Compare predictions:**
```bash
# Run prediction right after training (in train.py)
# Save predictions to file
# Compare with predictions from loaded model
```

## Performance Tips

### 1. Pre-build Docker Images
```bash
# Build once
docker-compose build

# Then run training multiple times without rebuilding
docker-compose run --rm trainer python train.py
```

### 2. Use Local MLflow (Not Docker)
If you have Python locally:
```bash
# Install dependencies
pip install -r requirements.txt

# Run training locally
python train.py

# Start MLflow UI
mlflow ui
```
This is faster since there's no Docker overhead.

### 3. Cache Model Loading
```python
# In your application, load model once and reuse:
_cached_model = None

def get_model():
    global _cached_model
    if _cached_model is None:
        _cached_model = mlflow.pyfunc.load_model(model_uri)
    return _cached_model
```

### 4. Use Model Registry
For production, register models:
```python
# After training
mlflow.register_model(
    f"runs:/{run_id}/model",
    "housing-price-model"
)

# Load by version (faster)
model = mlflow.pyfunc.load_model("models:/housing-price-model/1")
```

## Debugging Commands

### Check MLflow Configuration
```bash
docker-compose run --rm trainer python -c "
import mlflow
print('MLflow version:', mlflow.__version__)
print('Tracking URI:', mlflow.get_tracking_uri())
print('Artifact URI:', mlflow.get_artifact_uri())
"
```

### List Experiments
```bash
docker-compose run --rm trainer python -c "
import mlflow
mlflow.set_tracking_uri('file:///app/mlruns')
experiments = mlflow.search_experiments()
for exp in experiments:
    print(f'{exp.name}: {exp.experiment_id}')
"
```

### List Runs
```bash
docker-compose run --rm trainer python -c "
import mlflow
mlflow.set_tracking_uri('file:///app/mlruns')
runs = mlflow.search_runs(experiment_names=['housing-price-prediction'])
print(runs[['run_id', 'start_time', 'metrics.test_rmse']].head())
"
```

### Inspect Model Artifacts
```bash
# List model files
docker-compose run --rm trainer find /app/mlruns -name "MLmodel" -exec cat {} \;

# Check if model_definition.py is saved
docker-compose run --rm trainer find /app/mlruns -name "model_definition.py" -exec cat {} \;
```

## Still Having Issues?

### Check Your Setup
```bash
# Verify Docker version
docker --version  # Should be 20.10+
docker-compose --version  # Should be 1.29+

# Verify disk space
df -h

# Verify memory
free -h

# Check Docker resources
docker system df
```

### Clean Start
```bash
# Nuclear option: start fresh
./cleanup.sh  # Say yes to everything
docker system prune -a  # Clean all Docker resources
./run_demo.sh  # Start from scratch
```

### Get Logs
```bash
# All logs
docker-compose logs > debug.log

# Specific service
docker-compose logs mlflow-server > mlflow.log
docker-compose logs trainer > trainer.log
```

## Understanding the "Models from Code" Trade-offs

### Why Loading is Slower

**Pickle (Traditional):**
```python
# Load entire model as binary blob
model = pickle.load(file)  # Fast: 1-2s
```

**Models from Code:**
```python
# Step 1: Import code
from model_definition import HousingPriceModel  # ~500ms

# Step 2: Instantiate class
model_instance = HousingPriceModel()  # ~100ms

# Step 3: Load state
model_instance.model = unpickle(state)  # ~5-10s

# Step 4: Initialize sklearn components
# (This is the slow part - scikit-learn initialization)
```

### Why It's Worth It

1. **Portability**: Model works on any Python 3.10+ environment
2. **Transparency**: You can read and modify model code
3. **Security**: No arbitrary code execution from pickle
4. **Debugging**: Can inspect and debug model logic
5. **Version Control**: Model code can be tracked in Git

### When to Use Each Approach

**Use Pickle when:**
- Working locally only
- Need fastest load times
- Not sharing models
- Short-lived experiments

**Use Models from Code when:**
- Deploying to production
- Sharing models across teams
- Need transparency/auditability
- Long-term model storage
- Security is important

## Summary

✅ **Model loading takes 10-20s**: This is normal and expected  
✅ **Models appear in UI immediately after training**: Fixed with file-based tracking  
✅ **Server starts reliably**: Fixed with health checks  
✅ **Trade-off is worth it**: Portability > Speed for production  

Need more help? Check the other documentation files:
- `README.md` - Overview and getting started
- `QUICKSTART.md` - Quick commands
- `TECHNICAL_DETAILS.md` - How Models from Code works
- `CODE_EXAMPLES.md` - Specific code examples

