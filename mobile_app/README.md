# Mobile Application - Posture Analysis System

Cross-platform mobile application for real-time posture monitoring using Bluetooth accelerometer sensors.

## Overview

This Flutter-based application provides a dual-function interface for posture analysis: data collection for model training and real-time posture classification with instant feedback. The application integrates Bluetooth Low Energy sensor connectivity with cloud-based deep learning inference.

## Features

### Bluetooth Connectivity
- BLE device scanning and discovery
- Accelerometer sensor pairing
- Real-time data streaming
- Connection state management

### Data Collection Interface
- Live X, Y, Z accelerometer monitoring
- Real-time data visualization
- Timestamped data logging
- Export capabilities for training datasets

### Posture Analysis
- Three-class classification system:
  - **Normal** - Proper posture alignment
  - **Slouch** - Forward lean detected
  - **Hunch** - Excessive curvature detected
- Visual feedback with status indicators
- Real-time API integration
- Actionable posture recommendations

## Technical Stack

- **Flutter 3.6+** - UI framework
- **Dart** - Programming language
- **flutter_blue_plus 1.14.5** - BLE connectivity
- **fl_chart 0.64.0** - Data visualization
- **http 1.1.0** - API communication
- **permission_handler 11.0.1** - Runtime permissions

## Application Structure

```
mobile_app/
├── lib/
│   ├── main.dart                   # Application entry point
│   └── pages/
│       ├── scan_page.dart          # BLE device scanning
│       ├── data_page.dart          # Data collection interface
│       ├── chart_page.dart         # Real-time visualization
│       └── posture_analysis_page.dart  # Prediction interface
│
├── assets/                         # Visual resources
│   ├── posture_normal.png
│   ├── posture_slouch.png
│   ├── posture_hunch.png
│   └── posture_unknown.png
│
├── android/                        # Android platform configuration
├── test/                           # Unit and widget tests
├── pubspec.yaml                    # Dependency manifest
└── README.md
```

## Installation

### Prerequisites

- Flutter SDK 3.6 or higher
- Dart SDK 3.6 or higher
- Android Studio or VS Code with Flutter extensions
- Android device (API level 21+) or iOS device
- BLE-enabled accelerometer sensor

### Setup

```bash
cd mobile_app

# Install dependencies
flutter pub get

# Verify installation
flutter doctor

# Run application
flutter run
```

## Application Pages

### Scan Page

**Functionality:**
- BLE device discovery
- Device list with MAC addresses
- Connection initiation
- Permission management

**Usage:**
1. Launch application
2. Grant Bluetooth permissions
3. Initiate device scan
4. Select target sensor
5. Establish connection

### Data Page

**Functionality:**
- Connection status monitoring
- Real-time accelerometer display
- Navigation to visualization and analysis
- UUID configuration

**Technical Specifications:**
```dart
Target UUID: 00001001-1fb5-459e-8fcc-c5c9c331914b
Data Format: "timestamp,x,y,z" or "x,y,z"
```

### Chart Page

**Functionality:**
- Three-axis line charts (X, Y, Z)
- Color-coded visualization
- Real-time data updates
- Historical data retention

### Posture Analysis Page

**Functionality:**
- Start/stop controls
- Batch collection (20 samples)
- Cloud API communication
- Visual posture feedback

**Workflow:**
1. Initiate data collection
2. Accumulate 20 samples
3. Transmit batch to API
4. Receive classification
5. Display result with feedback

## API Integration

### Endpoint Configuration

```dart
static const String API_BASE_URL = 'https://posture-api-krqg.onrender.com';
static const int BATCH_SIZE = 20;
```

This hosted instance is now switched off. Run `backend/batch_api` and set its address here.

### Request Format

```json
POST /predict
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

### Response Format

```json
{
  "prediction": ["normal"]
}
```

The list has one label per window of 20 readings, so one batch returns one label.

## Configuration

### Android Permissions

Add to `android/app/src/main/AndroidManifest.xml`:

```xml
<uses-permission android:name="android.permission.BLUETOOTH" />
<uses-permission android:name="android.permission.BLUETOOTH_ADMIN" />
<uses-permission android:name="android.permission.BLUETOOTH_SCAN" />
<uses-permission android:name="android.permission.BLUETOOTH_CONNECT" />
<uses-permission android:name="android.permission.ACCESS_FINE_LOCATION" />
<uses-permission android:name="android.permission.ACCESS_COARSE_LOCATION" />
```

### Bluetooth UUID Configuration

Modify in `data_page.dart`:

```dart
final String targetUuid = "00001001-1fb5-459e-8fcc-c5c9c331914b";
```

### API Endpoint Configuration

Modify in `posture_analysis_page.dart`:

```dart
static const String API_BASE_URL = 'https://your-api-endpoint.com';
```

## Data Structures

### SensorData Class

```dart
class SensorData {
  final int timestamp;
  final double x;
  final double y;
  final double z;
  final DateTime time;
}
```

### BLE Data Format

```
Format 1: "timestamp,x,y,z"
Example: "1234567890,0.123,-0.456,0.789"

Format 2: "x,y,z"
Example: "0.123,-0.456,0.789"
```

## Testing

```bash
# Execute widget tests
flutter test

# Run integration tests
flutter drive --target=test_driver/app.dart
```

## Build Configuration

### Android APK

```bash
flutter build apk --release
```

### Android App Bundle

```bash
flutter build appbundle --release
```

### iOS Build

```bash
flutter build ios --release
```

## Troubleshooting

### Bluetooth Connectivity Issues
- Verify Bluetooth is enabled
- Confirm all permissions granted
- Check sensor power status
- Validate UUID configuration

### Connection Stability
- Maintain proximity to sensor
- Monitor sensor battery level
- Minimize electromagnetic interference

### API Communication Errors
- Verify network connectivity
- Confirm endpoint accessibility
- Validate request format
- Review backend logs

### Application Crashes

```bash
# View runtime logs
flutter logs

# Debug mode execution
flutter run --debug
```

## Performance Optimization

### Data Streaming
- Implement broadcast streams
- Apply backpressure handling
- Ensure proper subscription cleanup

### UI Responsiveness
- Asynchronous data processing
- Debounced chart updates
- Lazy loading implementation

### Battery Conservation
- Conditional scanning activation
- Idle sensor disconnection
- Optimized sampling rates

## Usage Scenarios

### Training Data Collection
1. Establish sensor connection
2. Access Data Page interface
3. Monitor data quality via charts
4. Record posture variations
5. Export for model training

### Real-time Monitoring
1. Connect to sensor device
2. Navigate to Analysis page
3. Initiate classification
4. Receive instant feedback
5. Adjust posture accordingly

## Security Considerations

- No personal data collection
- Local Bluetooth pairing only
- HTTPS-encrypted API communication
- No persistent data storage
- Anonymous usage patterns

---

**Technologies: Flutter, Dart, Bluetooth Low Energy, RESTful APIs**
