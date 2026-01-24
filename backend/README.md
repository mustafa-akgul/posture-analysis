# Backend - Posture Analysis System

Deep learning backend for real-time posture classification using CNN-LSTM hybrid architecture.

## Overview

This backend provides a RESTful API for posture classification based on accelerometer sensor data. The system implements a CNN-LSTM hybrid neural network optimized for time-series pattern recognition, deployed on cloud infrastructure for 24/7 availability.

## Architecture

### CNN-LSTM Hybrid Model

The model combines convolutional and recurrent neural networks for effective temporal pattern recognition:

```python
Model Architecture:
├── Conv1D(32 filters, kernel=3, activation='relu')
├── MaxPooling1D(pool_size=2)
├── Conv1D(64 filters, kernel=3, activation='relu')
├── MaxPooling1D(pool_size=2)
├── LSTM(64 units)
├── Dense(32, activation='relu')
└── Dense(3, activation='softmax')  # Classes: Normal, Slouch, Hunch
```

### Data Processing Pipeline

1. **Windowing** - Sliding window approach (size=20, stride=6)
2. **Normalization** - Standardization of accelerometer values
3. **Label Encoding** - String labels to numerical representation
4. **Batch Processing** - Efficient inference on data batches

## Directory Structure

```
backend/
├── cnn_lstm_hybrid_model/          # Primary model implementation
│   ├── cnn_lstm_model.py           # Architecture definition
│   ├── cnn_lstm_pipeline.py        # Training and inference pipeline
│   ├── cnn_lstm_train_predict.py   # Training script
│   └── __init__.py
│
├── archive/                         # Experimental implementations
│   ├── ensemble_model/             # RF + XGBoost ensemble
│   │   ├── main.py
│   │   ├── posture_pipeline.py
│   │   ├── optuna_parameter.py
│   │   └── Model_Notes.txt
│   └── predictions/                # Historical prediction results
│
├── datasets/                        # Training and test data
│   ├── new_dataset_x.csv
│   ├── test_x.csv
│   └── ...
│
├── models/                          # Serialized model artifacts
│   ├── cnn_lstm_model.h5
│   ├── model_data.pkl
│   └── ...
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.11 or higher
- pip package manager
- Virtual environment (recommended)

### Setup

```bash
cd backend

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Model Training

```bash
python cnn_lstm_hybrid_model/cnn_lstm_train_predict.py
```

**Training Process:**
1. Loads training data from `datasets/new_dataset_x.csv`
2. Generates windowed samples (window_size=20, stride=6)
3. Trains CNN-LSTM model for 20 epochs
4. Saves model artifacts (`cnn_lstm_model.h5`, `model_data.pkl`)
5. Evaluates on test dataset

## API Deployment

### Local Development

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Access API documentation at `http://localhost:8000/docs`

### Production Deployment

**Render Cloud Configuration:**
```
URL: https://posture-api-krqg.onrender.com
Runtime: Python 3.11
Build Command: pip install -r requirements.txt
Start Command: uvicorn main:app --host 0.0.0.0 --port 8000
```

## API Reference

### GET /

Health check endpoint.

**Response:**
```json
{
  "status": "online",
  "model": "CNN-LSTM Hybrid",
  "version": "1.0.0"
}
```

### POST /predict

Posture prediction endpoint.

**Request Body:**
```json
{
  "data": [
    {
      "timestamp": 1234567890,
      "x": 0.123,
      "y": -0.456,
      "z": 0.789
    },
    ...  // Minimum 20 samples recommended
  ]
}
```

**Response:**
```json
{
  "predictions": ["normal", "slouch", "hunch", ...],
  "count": 15,
  "timestamp": "2024-01-23T10:30:00Z"
}
```

**Status Codes:**
- `200` - Successful prediction
- `400` - Invalid request format
- `422` - Validation error
- `500` - Internal server error

## Model Specifications

### Input Format

- **Window Size:** 20 consecutive samples
- **Features:** 3 (x, y, z accelerometer values)
- **Input Shape:** (batch_size, 20, 3)
- **Data Type:** Float32

### Output Format

- **Classes:** 3 posture types
  - `0` - Normal
  - `1` - Slouch
  - `2` - Hunch
- **Output:** Categorical predictions per window

### Hyperparameters

```python
{
  "window_size": 20,
  "stride": 6,
  "epochs": 20,
  "batch_size": 32,
  "optimizer": "adam",
  "loss": "sparse_categorical_crossentropy",
  "validation_split": 0.2
}
```

## Pipeline Usage

### Loading Trained Model

```python
from cnn_lstm_hybrid_model.cnn_lstm_pipeline import CNNLSTMPipeline
import pandas as pd

# Initialize pipeline
pipeline = CNNLSTMPipeline(window_size=20, stride=6)

# Load saved model
pipeline.load_pipeline("model_data.pkl")

# Make predictions
test_data = pd.read_csv("datasets/test_x.csv")
predictions = pipeline.predict(test_data)
```

### Training New Model

```python
from cnn_lstm_hybrid_model.cnn_lstm_pipeline import CNNLSTMPipeline
import pandas as pd

# Load training data
df = pd.read_csv("datasets/new_dataset_x.csv")

# Initialize and train
pipeline = CNNLSTMPipeline(window_size=20, stride=6)
pipeline.fit(df, epochs=20, batch_size=32)

# Save trained model
pipeline.save_pipeline("model_data.pkl")
```

## Data Format

### CSV Structure

```csv
timestamp,x,y,z,label
1234567890,0.123,-0.456,0.789,normal
1234567891,0.125,-0.458,0.791,normal
1234567892,0.127,-0.460,0.793,slouch
```

**Field Specifications:**
- `timestamp` - Unix timestamp (milliseconds)
- `x, y, z` - Accelerometer measurements (float)
- `label` - Posture classification (normal, slouch, hunch)

## Experimental Models

### Ensemble Approach

The `archive/ensemble_model/` directory contains alternative implementations:

- **Random Forest + XGBoost** with VotingClassifier
- **Optuna-based** hyperparameter optimization
- **SelectKBest** feature selection

### Model Selection Rationale

CNN-LSTM hybrid was selected for production due to:
- Superior temporal pattern recognition
- GPU-optimized inference performance
- Native sequential data handling
- Reduced model size
- Enhanced noise robustness

## Performance Optimization

### Data Quality
- Consistent sensor placement
- Balanced class distribution
- Diverse posture variations
- Adequate sample volume

### Hyperparameter Tuning
- Window size adjustment
- Stride optimization
- Learning rate experimentation
- Architecture modification

### Augmentation Techniques
- Gaussian noise injection
- Time-series transformations
- Synthetic sample generation

## Troubleshooting

### Model Loading Issues

```python
import os
print(os.path.exists("model_data.pkl"))
print(os.path.exists("cnn_lstm_model.h5"))
```

### Accuracy Degradation
- Verify training data balance
- Check sensor calibration
- Confirm label consistency
- Review preprocessing steps

### API Errors
- Validate request schema
- Ensure minimum sample count (20)
- Verify numeric data types
- Check network connectivity

## Environment Configuration

```bash
# .env file
MODEL_PATH=model_data.pkl
KERAS_MODEL_PATH=cnn_lstm_model.h5
API_PORT=8000
LOG_LEVEL=info
```

## Docker Deployment

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

**Technologies: TensorFlow, Keras, FastAPI, Scikit-learn, NumPy, Pandas**
