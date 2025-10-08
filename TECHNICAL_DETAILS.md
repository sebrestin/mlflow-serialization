# Technical Details: MLflow Models from Code

## What is Models from Code?

The **Models from Code** feature (introduced in MLflow 2.12.2) fundamentally changes how MLflow stores machine learning models. Instead of using pickle serialization, it stores:

1. **Model definition** as Python source code
2. **Model state** (weights, parameters) separately
3. **Dependencies** explicitly listed

## Traditional Serialization (Pickle)

### How it works:
```python
# Traditional approach
mlflow.sklearn.log_model(sklearn_model, "model")
```

### What gets stored:
- Entire model object pickled as binary blob
- Python version and package versions in conda.yaml
- Model metadata in MLmodel file

### Problems:
- ❌ **Not portable**: Pickle is Python-version specific
- ❌ **Not transparent**: Binary blob, can't see model logic
- ❌ **Security risks**: Unpickling can execute arbitrary code
- ❌ **Hard to debug**: Can't inspect model without loading it
- ❌ **Fragile**: Breaks if class definitions change

## Models from Code Approach

### How it works:
```python
# Models from Code approach
mlflow.pyfunc.log_model(
    artifact_path="model",
    python_model=custom_model_instance,
    code_paths=["model_definition.py"]  # Key parameter!
)
```

### What gets stored:
```
model/
├── MLmodel                    # Model metadata
├── python_env.yaml           # Python environment spec
├── requirements.txt          # Pip dependencies
├── model_definition.py       # SOURCE CODE of model class
└── python_model.pkl          # Only model STATE (weights, etc.)
```

### Benefits:
- ✅ **Portable**: Code is version-agnostic
- ✅ **Transparent**: Model logic is readable Python
- ✅ **Secure**: No arbitrary code execution on load
- ✅ **Debuggable**: Can inspect and modify model code
- ✅ **Robust**: Explicit dependencies, clear contracts

## Code Structure Requirements

### Model Class Must Inherit from `mlflow.pyfunc.PythonModel`

```python
import mlflow

class MyModel(mlflow.pyfunc.PythonModel):
    """
    Custom model that will be stored as code.
    """
    
    def __init__(self, hyperparameters):
        """Initialize with hyperparameters."""
        self.param = hyperparameters
        self.trained_model = None
    
    def predict(self, context, model_input):
        """
        Required method for inference.
        
        Args:
            context: MLflow context (can be None)
            model_input: Input data (DataFrame, numpy array, etc.)
        
        Returns:
            Predictions
        """
        # Prediction logic here
        return self.trained_model.predict(model_input)
```

### Key Requirements:

1. **`predict(self, context, model_input)` method is mandatory**
   - This is the interface MLflow uses for inference
   - `context`: MLflow-provided context (usually not needed)
   - `model_input`: Input data for prediction

2. **Store state in instance variables**
   - Anything assigned to `self.*` gets pickled as state
   - Examples: `self.model`, `self.scaler`, `self.coefficients`

3. **All dependencies must be importable**
   - Listed in `pip_requirements` or `conda_env`
   - Available when model is loaded

## Logging the Model

### Basic Example:

```python
import mlflow
from model_definition import MyModel

# Create and train model
model = MyModel(n_estimators=100)
model.fit(X_train, y_train)

# Log to MLflow with code
with mlflow.start_run():
    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=model,
        code_paths=["model_definition.py"],  # Source code file(s)
        pip_requirements=[
            "scikit-learn>=1.3.0",
            "pandas>=2.0.0"
        ]
    )
```

### Advanced Options:

```python
mlflow.pyfunc.log_model(
    artifact_path="model",
    python_model=model,
    
    # Code files to include
    code_paths=["model_definition.py", "utils.py", "preprocessing.py"],
    
    # Conda environment (alternative to pip_requirements)
    conda_env={
        "channels": ["conda-forge"],
        "dependencies": [
            "python=3.10",
            "pip",
            {"pip": ["scikit-learn>=1.3.0"]}
        ]
    },
    
    # Or use pip requirements
    pip_requirements=[
        "scikit-learn>=1.3.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0"
    ],
    
    # Model signature (input/output schema)
    signature=mlflow.models.infer_signature(X_train, predictions),
    
    # Input example for documentation
    input_example=X_train.head(5),
    
    # Additional metadata
    metadata={"model_type": "RandomForest", "version": "1.0"}
)
```

## Loading and Using the Model

### Load from MLflow:

```python
import mlflow

# Load by run ID
model_uri = "runs:/abc123def456/model"
loaded_model = mlflow.pyfunc.load_model(model_uri)

# Load from model registry
model_uri = "models:/my-model/Production"
loaded_model = mlflow.pyfunc.load_model(model_uri)

# Make predictions
predictions = loaded_model.predict(new_data)
```

### What Happens on Load:

1. **MLflow reads `MLmodel` file** → Gets model metadata
2. **Creates Python environment** → Installs dependencies from requirements.txt
3. **Imports code files** → Loads model_definition.py
4. **Instantiates model class** → Creates model object
5. **Loads state** → Unpickles weights/parameters into model
6. **Returns wrapped model** → Ready for inference via `predict()`

## Comparison: Pickle vs Models from Code

| Aspect | Pickle | Models from Code |
|--------|--------|------------------|
| Storage | Binary blob | Python source code + state |
| Portability | Poor (version-specific) | Excellent (code is universal) |
| Transparency | Opaque | Fully readable |
| Security | Risky (arbitrary execution) | Safer (explicit code) |
| Debugging | Difficult | Easy (inspect code) |
| Size | Often larger | Usually smaller |
| Version compatibility | Fragile | Robust |

## Best Practices

### 1. Keep Model Definition Clean
```python
# Good: Clean, focused model class
class HousingModel(mlflow.pyfunc.PythonModel):
    def __init__(self, config):
        self.config = config
    
    def predict(self, context, model_input):
        return self.model.predict(model_input)
```

### 2. Separate Concerns
```python
# model_definition.py - Model class only
# preprocessing.py - Data preprocessing
# utils.py - Helper functions
# train.py - Training logic
```

### 3. Explicit Dependencies
```python
# Always specify versions
pip_requirements=[
    "scikit-learn==1.3.0",  # Exact version
    "pandas>=2.0.0,<3.0.0", # Version range
    "numpy~=1.24.0"         # Compatible versions
]
```

### 4. Document Your Model
```python
class MyModel(mlflow.pyfunc.PythonModel):
    """
    Detailed docstring explaining:
    - What the model does
    - Input format expected
    - Output format returned
    - Any special requirements
    """
```

### 5. Test Before Logging
```python
# Always test the model before logging
test_input = X_test.head(5)
predictions = model.predict(None, test_input)
assert predictions.shape[0] == 5, "Prediction failed"
```

## Common Patterns

### Pattern 1: Scikit-learn Wrapper
```python
class SklearnWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, sklearn_model):
        self.model = sklearn_model
    
    def predict(self, context, model_input):
        return self.model.predict(model_input)
```

### Pattern 2: Preprocessing Pipeline
```python
class ModelWithPreprocessing(mlflow.pyfunc.PythonModel):
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = RandomForestRegressor()
    
    def fit(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
    
    def predict(self, context, model_input):
        X_scaled = self.scaler.transform(model_input)
        return self.model.predict(X_scaled)
```

### Pattern 3: Ensemble Model
```python
class EnsembleModel(mlflow.pyfunc.PythonModel):
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights or [1/len(models)] * len(models)
    
    def predict(self, context, model_input):
        predictions = [m.predict(model_input) for m in self.models]
        return np.average(predictions, axis=0, weights=self.weights)
```

## Troubleshooting

### Issue: "Module not found" when loading model
**Solution**: Add the module to `pip_requirements` or `code_paths`

### Issue: "AttributeError" when calling predict
**Solution**: Ensure all required state is stored in instance variables

### Issue: Model loads but predictions are wrong
**Solution**: Verify that state is correctly saved and loaded

### Issue: Code file not found
**Solution**: Check that `code_paths` includes all necessary files

## References

- [MLflow Models from Code Documentation](https://mlflow.org/docs/latest/model/models-from-code.html)
- [MLflow Python Function Models](https://mlflow.org/docs/latest/python_api/mlflow.pyfunc.html)
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)

