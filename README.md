# MLflow Models from Code Demo

This project demonstrates MLflow's **Models from Code** feature (introduced in MLflow 2.12+), which allows you to define, store, and load models directly from code rather than relying on pickle serialization.

## Features

- **Docker containerization** for reproducible environments
- **MLflow tracking** for experiment management
- **Models from Code** - define models as Python code for better portability
- **Docker Compose** for easy orchestration of training and MLflow UI

## Project Structure

```
serialization_demo/
├── Dockerfile              # Container for training environment
├── docker-compose.yml      # Orchestrates MLflow server and training
├── requirements.txt        # Python dependencies
├── model_definition.py     # Model definition as code (MLflow Models from Code)
├── train.py               # Training script with MLflow logging
├── predict.py             # Example prediction script
└── README.md              # This file
```

## What is Models from Code?

Traditional MLflow model serialization uses pickle, which can have compatibility issues across different Python versions and environments. The **Models from Code** feature solves this by:

1. Storing the model definition as Python code
2. Saving only the model's state (weights/parameters)
3. Reconstructing the model from code at load time

This provides better:
- **Portability**: Works across different environments
- **Reproducibility**: Model definition is explicit
- **Security**: Avoids pickle deserialization risks
- **Transparency**: Model logic is human-readable

## Quick Start

### 1. Run Training with Docker Compose

```bash
# Start MLflow server and run training (with health checks!)
./run_demo.sh

# The MLflow UI will be available at http://localhost:5000
```

The demo script will:
- ✅ Build Docker images
- ✅ Start MLflow server with health checks
- ✅ Wait for server to be ready
- ✅ Run training automatically
- ✅ Show results immediately in UI

### 2. View Results

Open your browser and navigate to:
```
http://localhost:5000
```

You'll see:
- Logged parameters
- Training metrics (MSE, R²)
- The trained model with code artifacts

### 3. Load and Use the Model

After training, you can load and use the model:

```bash
# Run prediction script
docker-compose run --rm trainer python predict.py
```

**Note:** First model load takes 10-20 seconds. This is normal for Models from Code feature - it's reconstructing the model from Python code rather than loading a pickle file. Subsequent operations are faster!

## Manual Docker Commands

If you prefer not to use Docker Compose:

### Build the Docker image:
```bash
docker build -t mlflow-demo .
```

### Run training:
```bash
docker run --rm \
  -v $(pwd)/mlruns:/app/mlruns \
  mlflow-demo python train.py
```

### Start MLflow UI:
```bash
docker run --rm \
  -p 5000:5000 \
  -v $(pwd)/mlruns:/app/mlruns \
  mlflow-demo mlflow ui --host 0.0.0.0 --backend-store-uri /app/mlruns
```

## Model Details

The demo uses a **Random Forest Regressor** trained on the California Housing dataset:
- **Task**: Predict median house values
- **Features**: 8 housing-related features (income, house age, rooms, etc.)
- **Model**: Scikit-learn RandomForestRegressor wrapped in custom MLflow PythonModel

## Key Code Components

### Model Definition (`model_definition.py`)
```python
class HousingPriceModel(mlflow.pyfunc.PythonModel):
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        # Model initialization
    
    def fit(self, X, y):
        # Training logic
    
    def predict(self, context, model_input):
        # Prediction logic
```

### Training Script (`train.py`)
- Loads California Housing dataset
- Trains custom model
- Logs model using `code_paths` parameter (key for Models from Code)
- Records metrics and parameters to MLflow

## Requirements

- Docker
- Docker Compose (optional but recommended)

## Performance Notes

### Model Loading Time
**First load: 10-20 seconds** - This is normal and expected!

When loading models saved with "Models from Code":
1. MLflow imports the Python code (`model_definition.py`)
2. Instantiates the model class
3. Loads weights/state from pickle
4. Initializes scikit-learn components

**Why it's worth it:**
- ✅ Works across different Python versions
- ✅ Transparent (readable Python code)
- ✅ Secure (no arbitrary pickle execution)
- ✅ Portable across environments

See `TROUBLESHOOTING.md` for details and optimizations.

## Documentation

- `README.md` (this file) - Main documentation
- `QUICKSTART.md` - Quick reference guide
- `TECHNICAL_DETAILS.md` - Deep dive into Models from Code
- `CODE_EXAMPLES.md` - Specific code examples
- `PROJECT_OVERVIEW.md` - Architecture overview
- `TROUBLESHOOTING.md` - Issues and solutions ⭐ NEW!

## Learn More

- [MLflow Models from Code Documentation](https://mlflow.org/docs/latest/model/models-from-code.html)
- [MLflow Python API](https://mlflow.org/docs/latest/python_api/index.html)

