# Project Overview: MLflow Models from Code Demo

## 🎯 Purpose

This project demonstrates **MLflow's Models from Code** feature - a modern approach to ML model serialization that stores models as readable Python code instead of opaque pickle files.

## 📁 Project Files

### Core Files
| File | Description | Key Feature |
|------|-------------|-------------|
| `model_definition.py` | Model class definition | ⭐ **The heart of Models from Code** - stores model as code |
| `train.py` | Training script | Uses `code_paths` parameter to enable feature |
| `predict.py` | Inference script | Shows how to load and use saved models |

### Infrastructure
| File | Description |
|------|-------------|
| `Dockerfile` | Container definition for reproducible environment |
| `docker-compose.yml` | Orchestrates MLflow server + training container |
| `requirements.txt` | Python dependencies (MLflow, scikit-learn, pandas) |

### Documentation
| File | Description |
|------|-------------|
| `README.md` | Main documentation and getting started guide |
| `QUICKSTART.md` | Quick reference for common commands |
| `TECHNICAL_DETAILS.md` | Deep dive into Models from Code feature |
| `PROJECT_OVERVIEW.md` | This file - project structure overview |

### Scripts
| File | Description |
|------|-------------|
| `run_demo.sh` | One-command demo launcher |
| `cleanup.sh` | Clean up containers and artifacts |
| `.gitignore` | Git ignore rules (excludes mlruns/, __pycache__/, etc.) |

## 🚀 Quick Start

```bash
# 1. Run the demo
./run_demo.sh

# 2. Open MLflow UI
# Navigate to: http://localhost:5000

# 3. Make predictions with saved model
docker-compose run --rm trainer python predict.py
```

## 🔑 Key Concept: Models from Code

### Traditional Approach (Pickle)
```python
# Model saved as binary pickle file
mlflow.sklearn.log_model(model, "model")
# ❌ Not portable, opaque, security risks
```

### Models from Code Approach
```python
# Model saved as Python source code!
mlflow.pyfunc.log_model(
    artifact_path="model",
    python_model=model,
    code_paths=["model_definition.py"]  # ← Magic happens here
)
# ✅ Portable, transparent, secure
```

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Docker Compose                        │
├─────────────────────────┬───────────────────────────────────┤
│   MLflow Server         │   Training Container              │
│   (Port 5000)           │                                   │
│                         │   1. Load data                    │
│   - Tracking UI         │   2. Train model                  │
│   - Experiment logs     │   3. Log to MLflow                │
│   - Model artifacts     │      (with code_paths!)           │
│                         │   4. Save artifacts               │
└─────────────────────────┴───────────────────────────────────┘
                          │
                          ▼
                   ┌──────────────┐
                   │   mlruns/    │
                   │  (artifacts)  │
                   └──────────────┘
```

## 📊 What Gets Logged to MLflow

### Parameters
- `model_type`: RandomForestRegressor
- `n_estimators`: 100
- `max_depth`: 15
- `random_state`: 42

### Metrics
- Training & Test RMSE
- Training & Test R²
- Training & Test MAE
- Feature importance scores

### Artifacts
- **model_definition.py** (source code)
- Model state (weights/parameters)
- requirements.txt
- MLmodel (metadata)

## 🔬 Demo Model Details

**Dataset**: California Housing  
**Task**: Regression (predict median house value)  
**Features**: 8 numerical features
- MedInc: Median income in block
- HouseAge: Median house age
- AveRooms: Average number of rooms
- AveBedrms: Average number of bedrooms
- Population: Block population
- AveOccup: Average house occupancy
- Latitude: Latitude
- Longitude: Longitude

**Model**: Random Forest Regressor wrapped in custom PythonModel class

## 🛠️ Docker Services

### mlflow-server
- **Image**: Built from Dockerfile
- **Port**: 5000 (MLflow UI)
- **Volume**: ./mlruns (persistent storage)
- **Purpose**: Tracking server and web UI

### trainer
- **Image**: Built from Dockerfile
- **Volumes**: Code + mlruns
- **Environment**: MLFLOW_TRACKING_URI points to server
- **Purpose**: Run training and prediction scripts

## 🧪 Testing the Demo

### 1. Verify Docker Setup
```bash
docker --version
docker-compose --version
```

### 2. Build and Run
```bash
docker-compose up --build
```

### 3. Check Training Logs
```bash
docker-compose logs trainer
```

### 4. Access MLflow UI
```
http://localhost:5000
```

### 5. Run Predictions
```bash
docker-compose run --rm trainer python predict.py
```

## 📈 Expected Output

### Training Output
```
==============================================================
MLflow Models from Code Demo
==============================================================

Loading California Housing dataset...
Dataset shape: (20640, 8)
Features: MedInc, HouseAge, AveRooms, AveBedrms, Population, ...

Training set: 16512 samples
Test set: 4128 samples

==============================================================
Training Model
==============================================================
✓ Model training complete

Evaluating model...

==============================================================
Model Performance Metrics
==============================================================
Training Set:
  RMSE: 0.3242
  R²:   0.9135
  MAE:  0.2214

Test Set:
  RMSE: 0.5189
  R²:   0.8062
  MAE:  0.3544

==============================================================
Feature Importance
==============================================================
  MedInc              : 0.5234
  Longitude           : 0.1142
  Latitude            : 0.1095
  ...

==============================================================
Logging Model to MLflow (Models from Code)
==============================================================
✓ Model logged successfully with code artifacts

Run ID: abc123def456...
```

## 🎓 Learning Path

1. **Start Here**: Read `README.md` and `QUICKSTART.md`
2. **Run Demo**: Execute `./run_demo.sh`
3. **Explore Code**: 
   - `model_definition.py` - See model as code
   - `train.py` - See how code_paths is used
   - `predict.py` - See how model is loaded
4. **Deep Dive**: Read `TECHNICAL_DETAILS.md`
5. **Experiment**: Modify hyperparameters, try different models

## 🔄 Typical Workflow

```mermaid
graph LR
    A[Define Model] --> B[Train Model]
    B --> C[Log with code_paths]
    C --> D[View in MLflow UI]
    D --> E[Load & Predict]
    E --> F[Deploy to Production]
```

## 🎯 Key Takeaways

1. **Models from Code** stores model logic as Python files, not pickle
2. Use `code_paths` parameter when calling `mlflow.pyfunc.log_model()`
3. Model class must inherit from `mlflow.pyfunc.PythonModel`
4. Must implement `predict(self, context, model_input)` method
5. Better portability, transparency, and security than pickle

## 🚧 Extending the Demo

### Add New Features
1. Try different algorithms (XGBoost, LightGBM)
2. Add feature engineering in the model class
3. Implement custom metrics
4. Add model versioning

### Production Deployment
1. Register model in MLflow Model Registry
2. Create REST API endpoint
3. Add model monitoring
4. Implement A/B testing

## 📚 Additional Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Models from Code Guide](https://mlflow.org/docs/latest/model/models-from-code.html)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Docker Documentation](https://docs.docker.com/)

## 🤝 Contributing

Feel free to:
- Add new model examples
- Improve documentation
- Add more complex use cases
- Create notebooks for interactive exploration

## 📝 License

This is a demo project for educational purposes.

---

**Happy Model Building! 🚀**

