
import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter_blue_plus/flutter_blue_plus.dart';
import 'chart_page.dart';
import 'posture_analysis_page.dart';

class SensorData {
  final int timestamp;
  final double x;
  final double y;
  final double z;
  final DateTime time;

  SensorData({
    required this.timestamp,
    required this.x,
    required this.y,
    required this.z,
  }) : time = DateTime.now();


  Map<String, dynamic> toJson() {
    return {
      'timestamp': timestamp,
      'x': x,
      'y': y,
      'z': z,
    };
  }
}

class DataPage extends StatefulWidget {
  final BluetoothDevice device;

  const DataPage({Key? key, required this.device}) : super(key: key);

  @override
  _DataPageState createState() => _DataPageState();
}

class _DataPageState extends State<DataPage> {
  BluetoothCharacteristic? targetCharacteristic;
  StreamController<SensorData> dataStreamController = StreamController<SensorData>.broadcast();
  bool isConnected = false;
  String connectionStatus = 'Connecting...';
  SensorData? lastData;

  final String targetUuid = "00001001-1fb5-459e-8fcc-c5c9c331914b";

  @override
  void initState() {
    super.initState();
    discoverServices();


    widget.device.state.listen((state) {
      setState(() {
        isConnected = state == BluetoothDeviceState.connected;
        connectionStatus = isConnected ? 'Connected' : 'Disconnected';
      });
    });
  }

  Future<void> discoverServices() async {
    try {
      final services = await widget.device.discoverServices();


      for (BluetoothService service in services) {
        for (BluetoothCharacteristic characteristic in service.characteristics) {
          final uuid = characteristic.uuid.toString().toLowerCase();

          if (uuid == targetUuid.toLowerCase()) {
            if (characteristic.properties.notify) {
              targetCharacteristic = characteristic;
              await listenToCharacteristic();
              print("Target characteristic found and connected: $uuid");
              setState(() {
                connectionStatus = 'Receiving data...';
              });
              return;
            }
          }
        }
      }


      setState(() {
        connectionStatus = 'Target characteristic not found!';
      });
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Target characteristic not found!')),
      );
    } catch (e) {
      setState(() {
        connectionStatus = 'Service discovery error';
      });
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Service discovery error: $e')),
      );
    }
  }

  Future<void> listenToCharacteristic() async {
    if (targetCharacteristic == null) return;

    try {
      await targetCharacteristic!.setNotifyValue(true);

      targetCharacteristic!.value.listen((data) {
        String receivedData = String.fromCharCodes(data);
        SensorData? parsedData = parseData(receivedData);

        if (parsedData != null) {
          setState(() {
            lastData = parsedData;
          });
          sendDataToStream(parsedData);
        }
      });
    } catch (e) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Data listening error: $e')),
      );
    }
  }

  SensorData? parseData(String rawData) {
    try {

      List<String> parts = rawData.trim().split(',');

      if (parts.length == 4) {
        // Timestamp dahil
        int timestamp = int.parse(parts[0]);
        double x = double.parse(parts[1]);
        double y = double.parse(parts[2]);
        double z = double.parse(parts[3]);

        return SensorData(timestamp: timestamp, x: x, y: y, z: z);
      } else if (parts.length == 3) {

        double x = double.parse(parts[0]);
        double y = double.parse(parts[1]);
        double z = double.parse(parts[2]);

        return SensorData(
          timestamp: DateTime.now().millisecondsSinceEpoch,
          x: x,
          y: y,
          z: z,
        );
      }
    } catch (e) {
      print('Data parsing error: $e, Raw data: $rawData');
    }
    return null;
  }

  void sendDataToStream(SensorData data) {
    if (!dataStreamController.isClosed) {
      dataStreamController.add(data);
    }
  }

  void navigateToChartPage() {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (context) => EnhancedChartPage(dataStream: dataStreamController.stream),
      ),
    );
  }

  void navigateToPostureAnalysis() {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (context) => PostureAnalysisPage(
          dataStream: dataStreamController.stream,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Sensor Data'),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        actions: [
          IconButton(
            icon: Icon(Icons.show_chart),
            onPressed: targetCharacteristic != null ? navigateToChartPage : null,
          ),
          IconButton(
            icon: Icon(Icons.analytics),
            onPressed: targetCharacteristic != null ? navigateToPostureAnalysis : null,
          ),
        ],
      ),
      body: Padding(
        padding: EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Card(
              child: Padding(
                padding: EdgeInsets.all(16.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Device: ${widget.device.name}',
                      style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                    ),
                    SizedBox(height: 8),
                    Text('ID: ${widget.device.id}'),
                    SizedBox(height: 8),
                    Text('Target UUID: $targetUuid'),
                    SizedBox(height: 8),
                    Row(
                      children: [
                        Icon(
                          isConnected ? Icons.bluetooth_connected : Icons.bluetooth_disabled,
                          color: isConnected ? Colors.green : Colors.red,
                        ),
                        SizedBox(width: 8),
                        Text(
                          connectionStatus,
                          style: TextStyle(
                            color: isConnected ? Colors.green : Colors.red,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            SizedBox(height: 16),
            if (lastData != null)
              Card(
                child: Padding(
                  padding: EdgeInsets.all(16.0),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Latest Data:',
                        style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold),
                      ),
                      SizedBox(height: 12),
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceAround,
                        children: [
                          Column(
                            children: [
                              Text('X', style: TextStyle(fontWeight: FontWeight.bold, color: Colors.red)),
                              Text('${lastData!.x.toStringAsFixed(3)}'),
                            ],
                          ),
                          Column(
                            children: [
                              Text('Y', style: TextStyle(fontWeight: FontWeight.bold, color: Colors.green)),
                              Text('${lastData!.y.toStringAsFixed(3)}'),
                            ],
                          ),
                          Column(
                            children: [
                              Text('Z', style: TextStyle(fontWeight: FontWeight.bold, color: Colors.blue)),
                              Text('${lastData!.z.toStringAsFixed(3)}'),
                            ],
                          ),
                        ],
                      ),
                      SizedBox(height: 8),
                      Text(
                        'Time: ${lastData!.time.toString().substring(11, 19)}',
                        style: TextStyle(fontSize: 12, color: Colors.grey[600]),
                      ),
                    ],
                  ),
                ),
              ),
            SizedBox(height: 16),
            // Buttons
            if (targetCharacteristic != null) ...[
              SizedBox(
                width: double.infinity,
                child: ElevatedButton.icon(
                  onPressed: navigateToChartPage,
                  icon: Icon(Icons.show_chart),
                  label: Text('Chart View'),
                  style: ElevatedButton.styleFrom(
                    padding: EdgeInsets.symmetric(vertical: 12),
                    backgroundColor: Colors.blue,
                    foregroundColor: Colors.white,
                  ),
                ),
              ),
              SizedBox(height: 12),
              SizedBox(
                width: double.infinity,
                child: ElevatedButton.icon(
                  onPressed: navigateToPostureAnalysis,
                  icon: Icon(Icons.analytics),
                  label: Text('Posture Analysis'),
                  style: ElevatedButton.styleFrom(
                    padding: EdgeInsets.symmetric(vertical: 12),
                    backgroundColor: Colors.green,
                    foregroundColor: Colors.white,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    dataStreamController.close();
    super.dispose();
  }
}