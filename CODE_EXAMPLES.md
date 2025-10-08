# Code Examples: Models from Code Feature

This document highlights the key code sections that demonstrate MLflow's Models from Code feature.

## 1. Model Definition (model_definition.py)

The core of the "Models from Code" feature - defining your model as a Python class:

```python
import mlflow

class HousingPriceModel(mlflow.pyfunc.PythonModel):
    """Custom model that will be stored as CODE, not pickle."""
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        """Initialize with hyperparameters."""
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.model = None
        self.scaler = None
    
    def fit(self, X, y):
        """Train the model."""
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state
        )
        self.model.fit(X_scaled, y)
        return self
    
    def predict(self, context, model_input):
        """Make predictions - REQUIRED method for MLflow."""
        X_scaled = self.scaler.transform(model_input)
        return self.model.predict(X_scaled)
```

**Key Points:**
- Inherits from `mlflow.pyfunc.PythonModel`
- Must implement `predict(self, context, model_input)`
- State (model, scaler) stored in instance variables
- This file will be saved as readable Python code!

## 2. Training with Models from Code (train.py)

The crucial part - using `code_paths` parameter:

```python
import mlflow
from model_definition import HousingPriceModel

# Create and train model
model = HousingPriceModel(n_estimators=100, max_depth=15)
model.fit(X_train, y_train)

# Log to MLflow with Models from Code feature
with mlflow.start_run():
    # Log parameters
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 15)
    
    # Log metrics
    mlflow.log_metric("test_rmse", test_rmse)
    mlflow.log_metric("test_r2", test_r2)
    
    # 🔑 THE KEY: Log model with code_paths
    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=model,
        code_paths=["model_definition.py"],  # ← This enables Models from Code!
        pip_requirements=[
            "scikit-learn>=1.3.0",
            "pandas>=2.0.0",
            "numpy>=1.24.0"
        ]
    )
```

**What This Does:**
1. `python_model=model` - Passes your model instance
2. `code_paths=["model_definition.py"]` - **Stores model class as code**
3. Only model state (weights) gets pickled, not the entire model
4. Model definition stays as readable Python code

## 3. Loading and Using the Model (predict.py)

Loading the model is exactly the same as traditional MLflow:

```python
import mlflow

# Load model from MLflow
model_uri = f"runs:/{run_id}/model"
loaded_model = mlflow.pyfunc.load_model(model_uri)

# Make predictions (same interface)
predictions = loaded_model.predict(new_data)
```

**What Happens Behind the Scenes:**
1. MLflow reads the `MLmodel` metadata file
2. Sets up Python environment from requirements.txt
3. **Imports model_definition.py as Python code**
4. Creates instance of HousingPriceModel class
5. Loads pickled state (weights, scaler) into the instance
6. Returns ready-to-use model

## 4. Docker Setup (docker-compose.yml)

Orchestrating MLflow server and training:

```yaml
services:
  # MLflow tracking server
  mlflow-server:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/app/mlruns
    # CRITICAL: Use "mlflow server" not "mlflow ui"
    # and set --default-artifact-root for Models from Code!
    command: >
      mlflow server 
      --host 0.0.0.0 
      --port 5000
      --backend-store-uri file:///app/mlruns
      --default-artifact-root file:///app/mlruns
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 10s
      retries: 5

  # Training service
  trainer:
    build: .
    volumes:
      - ./mlruns:/app/mlruns
      - ./model_definition.py:/app/model_definition.py
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow-server:5000
    depends_on:
      mlflow-server:
        condition: service_healthy
    command: python train.py
```

**Key Points:**
- ⚠️ Use `mlflow server` NOT `mlflow ui` for proper artifact storage
- ⚠️ Must set `--default-artifact-root` for Models from Code to work
- ✅ Health checks ensure server is ready before training

## 5. Dockerfile

Simple Python environment with MLflow:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY model_definition.py .
COPY train.py .
COPY predict.py .

CMD ["python", "train.py"]
```

## Comparison: Traditional vs Models from Code

### Traditional Pickle Approach

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Entire model gets pickled
mlflow.sklearn.log_model(model, "model")

# Stored as binary blob
# ❌ Not human-readable
# ❌ Python version specific
# ❌ Can break if scikit-learn version changes
```

### Models from Code Approach

```python
from model_definition import HousingPriceModel

model = HousingPriceModel(n_estimators=100)
model.fit(X_train, y_train)

# Model class stored as code, only state pickled
mlflow.pyfunc.log_model(
    python_model=model,
    code_paths=["model_definition.py"]
)

# Stored as:
# ✅ model_definition.py (Python source code)
# ✅ python_model.pkl (only weights/state)
# ✅ requirements.txt (explicit dependencies)
```

## What Gets Saved?

### Traditional Approach
```
model/
├── MLmodel
├── conda.yaml
└── model.pkl  ← Entire model as binary blob
```

### Models from Code
```
model/
├── MLmodel              ← Metadata
├── python_env.yaml      ← Environment spec
├── requirements.txt     ← Dependencies
├── model_definition.py  ← YOUR MODEL AS CODE! 🎉
└── python_model.pkl     ← Only state (weights, scaler)
```

## Running the Examples

### Train and Log Model
```bash
# With Docker
docker-compose up --build

# Local (if you have dependencies installed)
python train.py
```

### View in MLflow UI
```bash
# Access at http://localhost:5000
# Navigate to: Experiments → housing-price-prediction
# Click on a run to see:
#   - Parameters tab
#   - Metrics tab
#   - Artifacts tab (see model_definition.py!)
```

### Load and Predict
```bash
# With Docker
docker-compose run --rm trainer python predict.py

# Local
python predict.py
```

## Customization Examples

### Example 1: Different Algorithm

```python
class XGBoostModel(mlflow.pyfunc.PythonModel):
    def __init__(self, n_estimators=100, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.model = None
    
    def fit(self, X, y):
        import xgboost as xgb
        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate
        )
        self.model.fit(X, y)
        return self
    
    def predict(self, context, model_input):
        return self.model.predict(model_input)
```

### Example 2: Multi-Step Pipeline

```python
class PipelineModel(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_selector = SelectKBest(k=5)
        self.model = RandomForestRegressor()
    
    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        X_selected = self.feature_selector.fit_transform(X_scaled, y)
        self.model.fit(X_selected, y)
        return self
    
    def predict(self, context, model_input):
        X_scaled = self.scaler.transform(model_input)
        X_selected = self.feature_selector.transform(X_scaled)
        return self.model.predict(X_selected)
```

### Example 3: Custom Preprocessing

```python
class ModelWithCustomPreprocessing(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.model = RandomForestRegressor()
        self.threshold = None
    
    def fit(self, X, y):
        # Custom preprocessing
        X_processed = self._preprocess(X, fit=True)
        self.model.fit(X_processed, y)
        return self
    
    def _preprocess(self, X, fit=False):
        # Your custom preprocessing logic
        if fit:
            self.threshold = X.mean()
        return (X - self.threshold).clip(lower=0)
    
    def predict(self, context, model_input):
        X_processed = self._preprocess(model_input, fit=False)
        return self.model.predict(X_processed)
```

## Key Takeaways

1. **Define models as classes** inheriting from `mlflow.pyfunc.PythonModel`
2. **Use `code_paths` parameter** when logging with `mlflow.pyfunc.log_model()`
3. **Implement `predict()` method** - this is what MLflow calls for inference
4. **Store state in `self.*`** - these get pickled (but not the class definition)
5. **Model code is readable** - stored as Python source files

## Benefits Summary

| Feature | Pickle | Models from Code |
|---------|--------|------------------|
| Readability | ❌ Binary | ✅ Python code |
| Portability | ❌ Version-specific | ✅ Universal |
| Transparency | ❌ Black box | ✅ Inspectable |
| Security | ⚠️ Risky | ✅ Safer |
| Debugging | ❌ Hard | ✅ Easy |

---

**Try it yourself!** Modify `model_definition.py` and run `./run_demo.sh`

