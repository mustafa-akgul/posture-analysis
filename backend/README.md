# Backend - Posture Analysis System

Training code and API servers for posture classification from accelerometer readings with a CNN-LSTM model.

The dataset and the trained model are not in this repository, because the readings were recorded with the wearable of the company where I did my internship. Everything below runs with your own recording in the format under [Data Format](#data-format).

## Directory Structure

```
backend/
├── batch_api/                       # First server version: 20 or more readings per request
│   ├── app.py
│   ├── cnn_lstm_hybrid_model/       # Model and pipeline used by this server
│   ├── requirements.txt
│   └── runtime.txt
│
├── realtime_api/                    # Later server version: one reading per request
│   ├── app.py
│   ├── cnn_lstm_hybrid_model/       # Model and pipeline used by this server
│   ├── requirements.txt
│   └── runtime.txt
│
├── cnn_lstm_hybrid_model/           # Training code
│   ├── cnn_lstm_model.py            # Architecture definition
│   ├── cnn_lstm_pipeline.py         # Windowing, training and saving
│   └── cnn_lstm_train_predict.py    # Training script
│
├── archive/                         # Earlier models
│   ├── ensemble_model/              # RF + XGBoost ensemble, tuned with Optuna
│   ├── predictions/                 # Predicted labels of earlier runs
│   └── new_predictions/
│
├── requirements.txt
└── README.md
```

## Model

```
Conv1D(32 filters, kernel=3, relu)
MaxPooling1D(2)
Conv1D(64 filters, kernel=3, relu)
MaxPooling1D(2)
LSTM(64 units)
Dense(32, relu)
Dense(3, softmax)      # hunch, normal, slouch
```

| | Training code and `batch_api` | `realtime_api` |
|---|---|---|
| Window size | 20 readings | 12 readings |
| Stride | 6 | 1 |
| Epochs | 20 | 30 |
| Batch size | 32 | 32 |
| Dropout before the output layer | none | 0.4 |

Both use the Adam optimizer, sparse categorical crossentropy and a 20% validation split.

## Model Training

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python cnn_lstm_hybrid_model/cnn_lstm_train_predict.py
```

The script reads `datasets/new_dataset_x.csv`, trains the model, saves `cnn_lstm_model.h5` and `model_data.pkl`, and prints the predictions for `datasets/test_x.csv`.

## Batch API

The mobile app in this repository uses this server. Save your recording as `batch_api/datasets/new_dataset.csv`, train once, then start the server:

```bash
cd backend/batch_api
pip install -r requirements.txt
python -c "import pandas as pd; from cnn_lstm_hybrid_model.cnn_lstm_pipeline import CNNLSTMPipeline as P; p = P().fit(pd.read_csv('datasets/new_dataset.csv')); p.save_pipeline('pipeline.pkl')"
uvicorn app:app --host 0.0.0.0 --port 8000
```

### POST /predict

```json
{
  "data": [
    {"timestamp": 1234567890, "x": 0.123, "y": -0.456, "z": 0.789}
  ]
}
```

The answer has one label per window. 20 readings give one label, 32 readings give three:

```json
{"prediction": ["normal", "normal", "slouch"]}
```

With fewer than 20 readings, `prediction` is empty and an `error` field explains why.

## Real-time API

Save your recording as `realtime_api/cnn_lstm_hybrid_model/datasets/new_dataset.csv`, then:

```bash
cd backend/realtime_api
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

The first start trains the model and saves `pipeline.pkl` and `pipeline_model.keras`. Later starts load them.

### POST /predict

```json
{"x": 0.123, "y": -0.456, "z": 0.789}
```

The server keeps the last 12 readings. It answers `"status": "collecting"` until the window is full. After that, every request returns a label:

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

The label combines three predictions: the full window, the last 10 readings and the last 5 readings, with weights 0.1, 0.5 and 0.4.

### Other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Status, version and pipeline statistics |
| `GET /health` | Whether the model is loaded and the window is full |
| `GET /config` | Window size, smoothing factor and weighting |
| `GET /pipeline_stats` | Buffer and stability counters |
| `POST /update_smoothing` | Set `smoothing_factor` between 0 and 1 |
| `POST /reset` | Clear the buffer and the prediction history |
| `POST /reset/hard` | Also clear the model state |
| `POST /reset/full` | Load the saved pipeline again |
| `GET /debug/buffer` | Readings currently in the window |
| `GET /debug/last_predictions` | Recent class probabilities |

### Notes

- The server keeps one window in memory, so it follows one device at a time.
- Set the thresholds in `detect_strong_change` to the unit of your sensor. They decide when a new posture skips the smoothing.

Interactive documentation of both servers is at `http://localhost:8000/docs`.

## Data Format

```csv
timestamp,x,y,z,label
1234567890,0.123,-0.456,0.789,normal
1234567891,0.125,-0.458,0.791,slouch
```

- `x, y, z`: accelerometer values
- `label`: `normal`, `slouch` or `hunch`
- `timestamp` is not used by the model.

## Earlier Models

`archive/ensemble_model/` holds a Random Forest and XGBoost ensemble (VotingClassifier) with SelectKBest feature selection and Optuna tuning. The CNN-LSTM was chosen for live use because it follows movement over time.
