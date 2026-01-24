import 'dart:async';
import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'data_page.dart';

class PostureAnalysisPage extends StatefulWidget {
  final Stream<SensorData> dataStream;
  const PostureAnalysisPage({
    Key? key,
    required this.dataStream,
  }) : super(key: key);

  @override
  _PostureAnalysisPageState createState() => _PostureAnalysisPageState();
}

class _PostureAnalysisPageState extends State<PostureAnalysisPage> {
  StreamSubscription<SensorData>? dataSubscription;
  List<SensorData> dataBuffer = [];
  List<PosturePrediction> predictions = [];
  bool isAnalyzing = false;
  bool isCollecting = false;
  String status = 'Ready';
  String posture = 'Unknown';

  static const String API_BASE_URL = 'https://posture-api-krqg.onrender.com';
  static const int BATCH_SIZE = 20;

  @override
  void initState() {
    super.initState();
  }

  void startDataCollection() {
    setState(() {
      isCollecting = true;
      status = "Data collection started";
      dataBuffer.clear();
      posture = 'Waiting for analysis...';
    });
    dataSubscription = widget.dataStream.listen((data) {
      if (isCollecting) {
        dataBuffer.add(data);
        setState(() {});
        if (dataBuffer.length >= BATCH_SIZE) {
          sendBatchForAnalysis();
        }
      }
    });
  }

  void stopDataCollection() {
    setState(() {
      isCollecting = false;
      status = "Data collection stopped";
    });
    dataSubscription?.cancel();
    if (dataBuffer.isNotEmpty) {
      sendBatchForAnalysis();
    }
  }

  Future<void> sendBatchForAnalysis() async {
    if (dataBuffer.isEmpty || isAnalyzing) return;
    setState(() {
      isAnalyzing = true;
      status = "Analyzing...";
    });
    try {
      List<Map<String, dynamic>> batchData = dataBuffer.map((data) => data.toJson()).toList();
      final response = await http.post(
        Uri.parse('$API_BASE_URL/predict'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'data': batchData}),
      );

      if (response.statusCode == 200) {
        final responseData = jsonDecode(response.body);
        if (responseData['prediction'] != null) {
          List<PosturePrediction> newPredictions = [];
          for (var p in responseData['prediction']) {
            newPredictions.add(PosturePrediction(posture: p, timestamp: DateTime.now()));
          }
          setState(() {
            predictions.addAll(newPredictions);
            if (newPredictions.isNotEmpty) {
              posture = newPredictions.last.posture;
            }
            status = 'Analysis completed (${newPredictions.length} results)';
          });
        }
      } else {
        setState(() {
          status = 'API Error: ${response.statusCode}';
        });
        _showErrorDialog('API Error', 'HTTP ${response.statusCode}: ${response.body}');
      }
    } catch (e) {
      setState(() {
        status = 'Connection Error: $e';
      });
      _showErrorDialog('Connection Error', e.toString());
    } finally {
      setState(() {
        isAnalyzing = false;
        dataBuffer.clear(); // Clear the buffer after analysis
      });
    }
  }

  void _showErrorDialog(String title, String message) {
    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: Text(title),
        content: Text(message),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: Text('OK'),
          ),
        ],
      ),
    );
  }

  String _getPostureImagePath(String posture) {
    String lowerposture = posture.toLowerCase();
    if (lowerposture.contains('normal')) {
      return 'assets/posture_normal.png';
    } else if (lowerposture.contains('hunch')) {
      return 'assets/posture_hunch.png';
    } else if (lowerposture.contains('slouch')) {
      return 'assets/posture_slouch.png';
    } else {
      return 'assets/posture_unknown.png';
    }

  }
  String _getPostureMessage(String posture) {
    String lowerposture = posture.toLowerCase();
    if (lowerposture.contains('normal')) {
      return "Great! You're maintaining good posture, keep it up 👍";
    } else if (lowerposture.contains('slouch')) {
      return "Attention! You're slightly slouched, try to straighten up ⚠️";
    } else if (lowerposture.contains('hunch')) {
      return "Warning! You're hunched over, pull your shoulders back 🛑";
    } else {
      return "Posture could not be detected, please try to stay still.";
    }
  }



  Color _getPostureColor(String posture) {
    String lowerposture = posture.toLowerCase();
    if (lowerposture.contains('normal')) {
      return Colors.green;
    } else if (lowerposture.contains('hunch')) {
      return Colors.red;
    } else if (lowerposture.contains('slouch')) {
      return Colors.orange;
    } else {
      return Colors.grey;
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Posture Analysis'),
        backgroundColor: Colors.lightBlue,
        foregroundColor: Colors.white,
      ),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          children: [
            Card(
              elevation: 4,
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(15)),
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  children: [
                    Text('Control Panel', style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
                    SizedBox(height: 16),
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                      children: [
                        ElevatedButton.icon(
                          onPressed: !isCollecting ? startDataCollection : null,
                          icon: Icon(Icons.play_arrow),
                          label: Text('Start'),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: Colors.green,
                            foregroundColor: Colors.white,
                          ),
                        ),
                        ElevatedButton.icon(
                          onPressed: isCollecting ? stopDataCollection : null,
                          icon: Icon(Icons.stop),
                          label: Text('Stop'),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: Colors.red,
                            foregroundColor: Colors.white,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            SizedBox(height: 20),

            Expanded(
              child: Container(
                padding: const EdgeInsets.all(16.0),
                decoration: BoxDecoration(
                  color: Colors.blue.withOpacity(0.05),
                  borderRadius: BorderRadius.circular(15),
                ),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Text(
                      'Your Current Posture:',
                      style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold, color: Colors.blue),
                    ),
                    SizedBox(height: 10),
                    SizedBox(
                      height: 200,
                      child: Image.asset(
                        _getPostureImagePath(posture),
                        fit: BoxFit.contain,
                      ),
                    ),
                    SizedBox(height: 20),
                    Text(
                      posture.toUpperCase(),
                      style: TextStyle(
                        fontSize: 28,
                        fontWeight: FontWeight.bold,
                        color: _getPostureColor(posture),
                      ),
                    ),
                    SizedBox(height: 10),
                    Text(
                      _getPostureMessage(posture),
                      textAlign: TextAlign.center,
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.w500,
                        color: _getPostureColor(posture),
                      ),),
                    SizedBox(height: 10),
                    Text(
                      "Collecting data for best results: ${dataBuffer.length} / $BATCH_SIZE",
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.w500, color: Colors.black87),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    dataSubscription?.cancel();
    super.dispose();
  }
}

class PosturePrediction {
  final String posture;
  final DateTime timestamp;

  PosturePrediction({
    required this.posture,
    required this.timestamp,
  });

  factory PosturePrediction.fromJson(Map<String, dynamic> json) {
    return PosturePrediction(
      posture: json['posture'] ?? json['prediction'] ?? 'unknown',
      timestamp: DateTime.now(),
    );
  }
}