# Posture Analysis System

A real-time posture analysis system combining deep learning with mobile technology for automated body posture classification using accelerometer sensor data.

## Overview

This project implements an end-to-end solution for monitoring and classifying human posture in real-time. The system utilizes a CNN-LSTM hybrid neural network deployed on cloud infrastructure, integrated with a mobile application for data collection and real-time feedback.

The API was deployed on Render. That hosted instance is now switched off, so run the server yourself as described under [Installation and Setup](#installation-and-setup).

**Key Capabilities:**
- Real-time posture classification (Normal, Slouch, Hunch)
- Bluetooth-enabled accelerometer sensor integration
- Cloud-deployed deep learning inference
- Cross-platform mobile application

## Data and Trained Model

This repository contains the code. The dataset (about 3,200 labeled readings) and the trained model are not shared, because the readings were recorded with the wearable of the company where I did my internship. To run the code, record your own readings in the format under [Data Format](#data-format).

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
├── backend/
│   ├── batch_api/                    # First server version: 20 or more readings per request
│   ├── realtime_api/                 # Later server version: one reading per request
│   ├── cnn_lstm_hybrid_model/        # CNN-LSTM training code
│   │   ├── cnn_lstm_model.py         # Model architecture
│   │   ├── cnn_lstm_pipeline.py      # Windowing, training and saving
│   │   └── cnn_lstm_train_predict.py # Training script
│   ├── archive/                      # Earlier models and their predictions
│   │   └── ensemble_model/           # RF + XGBoost ensemble
│   ├── requirements.txt              # Python dependencies
│   └── README.md                     # Backend documentation
│
├── mobile_app/                       # Flutter application
│   ├── lib/
│   │   ├── main.dart                 # Application entry point
│   │   └── pages/
│   │       ├── scan_page.dart        # BLE device scanning
│   │       ├── data_page.dart        # Data collection interface
│   │       ├── chart_page.dart       # Real-time visualization
│   │       └── posture_analysis_page.dart # Prediction interface
│   ├── assets/                       # Visual resources
│   ├── pubspec.yaml                  # Flutter dependencies
│   └── README.md                     # Mobile app documentation
│
└── README.md                         # This file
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

These values belong to the training code and `batch_api`. `realtime_api` uses a window of 12, a stride of 1, 30 epochs and one dropout layer.

**Input and Output:**
- Classes: 3 (Normal, Slouch, Hunch)
- Input shape: (batch_size, 20, 3)
- Validation split: 20%

## API Documentation

The server exists in two versions. The mobile app in this repository uses the first one.

| | `batch_api` | `realtime_api` |
|---|---|---|
| One request carries | 20 or more readings | one reading |
| Window / stride | 20 / 6 | 12 / 1 |
| Answer | one label per window | label, confidence and class probabilities |
| Newest readings | same weight as the rest | weigh more than older ones |

### Batch API: POST /predict

```json
{
  "data": [
    {"timestamp": 1234567890, "x": 0.123, "y": -0.456, "z": 0.789}
  ]
}
```

With 32 readings the answer has three labels:

```json
{"prediction": ["normal", "normal", "slouch"]}
```

With fewer than 20 readings, `prediction` is empty and an `error` field explains why.

### Real-time API: POST /predict

```json
{"x": 0.123, "y": -0.456, "z": 0.789}
```

The first 11 readings fill the window:

```json
{"status": "collecting", "message": "Kalibrasyon için veri toplanıyor...", "buffer_size": 11, "window_size": 12, "progress_percentage": 91.7}
```

From the 12th reading on, every request returns a label:

```json
{
  "status": "ok",
  "posture": "normal",
  "confidence": 0.998,
  "buffer_size": 12,
  "all_predictions": {"hunch": 0.0, "normal": 0.998, "slouch": 0.002},
  "stability": {"stable_count": 1, "is_stable": false, "last_prediction": 1}
}
```

The other endpoints (reset, statistics, health) are listed in the [backend documentation](backend/README.md).

## Installation and Setup

### Real-time API

Save your recording as `backend/realtime_api/cnn_lstm_hybrid_model/datasets/new_dataset.csv`, then:

```bash
cd backend/realtime_api
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

The first start trains the model on that file and saves it. Later starts load the saved model.

### Batch API

Save your recording as `backend/batch_api/datasets/new_dataset.csv`, then train once and start the server:

```bash
cd backend/batch_api
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -c "import pandas as pd; from cnn_lstm_hybrid_model.cnn_lstm_pipeline import CNNLSTMPipeline as P; p = P().fit(pd.read_csv('datasets/new_dataset.csv')); p.save_pipeline('pipeline.pkl')"
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Mobile Application Setup

Set `API_BASE_URL` in `lib/pages/posture_analysis_page.dart` to the address of your batch API, then:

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

The CNN-LSTM was chosen for live use because it follows movement over time.

### Technical Considerations
- Model persistence using pickle and HDF5 formats
- Sliding window approach for time-series processing
- Label encoding for class representation
- RESTful API design for scalability

## Deployment

Each server folder has its own `requirements.txt` and `runtime.txt` (Python 3.11) for a host such as Render. `realtime_api/app.py` also starts with `python app.py` and reads the port from the `PORT` variable.

## References

- TensorFlow Documentation: https://www.tensorflow.org/
- Flutter Documentation: https://flutter.dev/
- FastAPI Documentation: https://fastapi.tiangolo.com/

---

**Built with TensorFlow, Keras, FastAPI, and Flutter**
