# Posture Analysis System

A real-time posture analysis system combining deep learning with mobile technology for automated body posture classification using accelerometer sensor data.

## Overview

This project implements an end-to-end solution for monitoring and classifying human posture in real-time. The system utilizes a CNN-LSTM hybrid neural network deployed on cloud infrastructure, integrated with a mobile application for data collection and real-time feedback.

**Key Capabilities:**
- Real-time posture classification (Normal, Slouch, Hunch)
- Bluetooth-enabled accelerometer sensor integration
- Cloud-deployed deep learning inference
- Cross-platform mobile application

## System Architecture

```
┌─────────────────┐      Bluetooth       ┌──────────────────┐
│  Accelerometer  │ ◄─────────────────► │   Mobile App     │
│     Sensor      │                      │   (Flutter)      │
└─────────────────┘                      └────────┬─────────┘
                                                  │
                                              HTTP/REST
                                                  │
                                         ┌────────▼─────────┐
                                         │   FastAPI        │
                                         │   Backend        │
                                         │  (Render Cloud)  │
                                         └────────┬─────────┘
                                                  │
                                         ┌────────▼─────────┐
                                         │  CNN-LSTM Model  │
                                         │   Prediction     │
                                         └──────────────────┘
```

## Technical Stack

### Backend
- **Python 3.11+** - Core programming language
- **TensorFlow/Keras** - Deep learning framework
- **FastAPI** - High-performance web framework
- **Scikit-learn** - Data preprocessing and utilities
- **NumPy & Pandas** - Numerical computing and data manipulation

### Mobile Application
- **Flutter 3.6+** - Cross-platform UI framework
- **Dart** - Application programming language
- **flutter_blue_plus** - Bluetooth Low Energy connectivity
- **fl_chart** - Data visualization
- **http** - RESTful API communication

### Infrastructure
- **Render Cloud** - API hosting and deployment
- **Git** - Version control system

## Project Structure

```
posture-analysis/
├── backend/                          # Backend API and ML models
│   ├── cnn_lstm_hybrid_model/       # CNN-LSTM implementation
│   │   ├── cnn_lstm_model.py        # Model architecture
│   │   ├── cnn_lstm_pipeline.py     # Training pipeline
│   │   └── cnn_lstm_train_predict.py # Training script
│   ├── archive/                      # Experimental models
│   │   └── ensemble_model/          # RF + XGBoost ensemble
│   ├── datasets/                     # Training and test data
│   ├── models/                       # Saved model artifacts
│   ├── requirements.txt             # Python dependencies
│   └── README.md                    # Backend documentation
│
├── mobile_app/                      # Flutter application
│   ├── lib/
│   │   ├── main.dart               # Application entry point
│   │   └── pages/
│   │       ├── scan_page.dart      # BLE device scanning
│   │       ├── data_page.dart      # Data collection interface
│   │       ├── chart_page.dart     # Real-time visualization
│   │       └── posture_analysis_page.dart # Prediction interface
│   ├── assets/                     # Visual resources
│   ├── pubspec.yaml                # Flutter dependencies
│   └── README.md                   # Mobile app documentation
│
└── README.md                       # This file
```

## Model Architecture

The system employs a CNN-LSTM hybrid neural network optimized for time-series classification:

**Architecture:**
- Conv1D layers (32, 64 filters) with MaxPooling for spatial feature extraction
- LSTM layer (64 units) for temporal pattern recognition
- Dense layers for final classification

**Training Configuration:**
- Window size: 20 samples
- Stride: 6 samples
- Epochs: 20
- Batch size: 32
- Optimizer: Adam
- Loss function: Sparse categorical crossentropy

**Performance:**
- Classes: 3 (Normal, Slouch, Hunch)
- Input shape: (batch_size, 20, 3)
- Validation split: 20%

## API Documentation

### Production Endpoint
```
https://posture-api-krqg.onrender.com
```

### POST /predict

**Request:**
```json
{
  "data": [
    {
      "timestamp": 1234567890,
      "x": 0.123,
      "y": -0.456,
      "z": 0.789
    },
    ...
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

## Installation and Setup

### Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Training:**
```bash
python cnn_lstm_hybrid_model/cnn_lstm_train_predict.py
```

**Local API Server:**
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Mobile Application Setup

```bash
cd mobile_app
flutter pub get
flutter run
```

## Data Format

**CSV Structure:**
```csv
timestamp,x,y,z,label
1234567890,0.123,-0.456,0.789,normal
1234567891,0.125,-0.458,0.791,slouch
```

**Bluetooth Data Format:**
```
Format 1: "timestamp,x,y,z"
Format 2: "x,y,z"
```

## Usage

### Data Collection Mode
1. Connect to Bluetooth accelerometer sensor
2. Navigate to Data Page
3. Monitor real-time X, Y, Z values
4. View data visualization in Chart Page
5. Export data for model training

### Real-time Analysis Mode
1. Connect to sensor
2. Navigate to Posture Analysis
3. Initiate data collection
4. Receive instant posture feedback
5. Monitor classification results

## Development Notes

### Experimental Models
The `archive/` directory contains alternative approaches:
- Ensemble model (Random Forest + XGBoost)
- Hyperparameter optimization with Optuna
- Feature selection implementations

The CNN-LSTM hybrid was selected for production deployment due to superior temporal pattern recognition and inference performance.

### Technical Considerations
- Model persistence using pickle and HDF5 formats
- Sliding window approach for time-series processing
- Label encoding for class representation
- RESTful API design for scalability

## Deployment

The backend API is deployed on Render Cloud with the following configuration:

**Environment Variables:**
```
MODEL_PATH=model_data.pkl
KERAS_MODEL_PATH=cnn_lstm_model.h5
API_PORT=8000
```

**Docker Support:**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## References

- TensorFlow Documentation: https://www.tensorflow.org/
- Flutter Documentation: https://flutter.dev/
- FastAPI Documentation: https://fastapi.tiangolo.com/

---

**Built with TensorFlow, Keras, FastAPI, and Flutter**
