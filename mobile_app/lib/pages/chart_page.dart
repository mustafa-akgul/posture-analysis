
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';
import 'data_page.dart';
import 'package:path_provider/path_provider.dart';
import 'package:permission_handler/permission_handler.dart';


enum PostureLabel {
  normal('Normal', Colors.green),
  slouch('Slouch', Colors.orange),
  hunch('Hunch', Colors.red),
  unknown('Unknown', Colors.grey);

  const PostureLabel(this.displayName, this.color);
  final String displayName;
  final Color color;
}


class LabeledData {
  final double x, y, z;
  final DateTime timestamp;
  final PostureLabel label;

  LabeledData({
    required this.x,
    required this.y,
    required this.z,
    required this.timestamp,
    required this.label,
  });

  Map<String, dynamic> toJson() => {
    'x': x,
    'y': y,
    'z': z,
    'timestamp': timestamp.toIso8601String(),
    'label': label.name,
  };

  factory LabeledData.fromJson(Map<String, dynamic> json) => LabeledData(
    x: json['x'],
    y: json['y'],
    z: json['z'],
    timestamp: DateTime.parse(json['timestamp']),
    label: PostureLabel.values.firstWhere((e) => e.name == json['label']),
  );
}

class EnhancedChartPage extends StatefulWidget {
  final Stream<SensorData> dataStream;

  const EnhancedChartPage({Key? key, required this.dataStream}) : super(key: key);

  @override
  _EnhancedChartPageState createState() => _EnhancedChartPageState();
}

class _EnhancedChartPageState extends State<EnhancedChartPage> {
  List<FlSpot> xData = [];
  List<FlSpot> yData = [];
  List<FlSpot> zData = [];
  List<LabeledData> labeledDataList = [];
  List<LabeledData> tempLabeledDataList = [];
  List<DateTime> timeStamps = [];

  late StreamSubscription<SensorData> dataSubscription;
  int maxDataPoints = 100;
  DateTime? startTime;


  PostureLabel currentLabel = PostureLabel.unknown;
  bool isRecording = false;


  double currentX = 0, currentY = 0, currentZ = 0;


  DateTime? sessionStartTime;
  Timer? _timer;
  Duration _elapsedTime = Duration.zero;
  int _sessionLabelCount = 0;

  @override
  void initState() {
    super.initState();
    listenToDataStream();
    requestPermissions();
    loadPreviousData();
    startTimer();
  }


  void startTimer() {
    sessionStartTime = DateTime.now();
    _timer = Timer.periodic(Duration(seconds: 1), (timer) {
      if (mounted) {
        setState(() {
          _elapsedTime = DateTime.now().difference(sessionStartTime!);
        });
      }
    });
  }


  void resetTimer() {
    setState(() {
      sessionStartTime = DateTime.now();
      _elapsedTime = Duration.zero;
      _sessionLabelCount = 0;
    });
  }


  Future<void> requestPermissions() async {
    if (Platform.isAndroid) {

      await Permission.manageExternalStorage.request();
      await Permission.storage.request();
    }
  }

  void listenToDataStream() {
    dataSubscription = widget.dataStream.listen((sensorData) {
      final now = DateTime.now();


      tempLabeledDataList.add(
        LabeledData(
          x: sensorData.x,
          y: sensorData.y,
          z: sensorData.z,
          timestamp: now,
          label: PostureLabel.unknown,
        ),
      );


      updateChartData(sensorData.x, sensorData.y, sensorData.z);

      currentX = sensorData.x;
      currentY = sensorData.y;
      currentZ = sensorData.z;
    });
  }

  void updateChartData(double x, double y, double z) {
    setState(() {
      final now = DateTime.now();
      startTime ??= now;

      final secondsFromStart = now.difference(startTime!).inMilliseconds / 1000.0;

      xData.add(FlSpot(secondsFromStart, x));
      yData.add(FlSpot(secondsFromStart, y));
      zData.add(FlSpot(secondsFromStart, z));
      timeStamps.add(now);

      if (xData.length > maxDataPoints) {
        xData.removeAt(0);
        yData.removeAt(0);
        zData.removeAt(0);
        timeStamps.removeAt(0);
        startTime = timeStamps.first;


        for (int i = 0; i < xData.length; i++) {
          final newTime = timeStamps[i].difference(startTime!).inMilliseconds / 1000.0;
          xData[i] = FlSpot(newTime, xData[i].y);
          yData[i] = FlSpot(newTime, yData[i].y);
          zData[i] = FlSpot(newTime, zData[i].y);
        }
      }
    });
  }


  void addLabel(PostureLabel label) async {
    if (tempLabeledDataList.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Etiketlenecek veri yok!'),
          backgroundColor: Colors.red,
          duration: Duration(seconds: 2),
        ),
      );
      return;
    }


    final labeledBatch = tempLabeledDataList.map((data) {
      return LabeledData(
        x: data.x,
        y: data.y,
        z: data.z,
        timestamp: data.timestamp,
        label: label,
      );
    }).toList();

    setState(() {
      labeledDataList.addAll(labeledBatch);
      _sessionLabelCount++;
      tempLabeledDataList.clear();
      xData.clear();
      yData.clear();
      zData.clear();
      timeStamps.clear();
      startTime = null;
    });

    await saveDataToFile();

    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text('Bir "${label.displayName}" pozisyonu verisi kaydedildi ve sıfırlandı!'),
        backgroundColor: label.color,
        duration: Duration(seconds: 2),
      ),
    );
  }


  Future<void> saveDataToFile() async {
    try {
      Directory? directory;

      if (Platform.isAndroid) {
        try {
          directory = Directory('/storage/emulated/0/Download');
          if (!await directory.exists()) {
            directory = await getExternalStorageDirectory();
            if (directory != null) {
              directory = Directory('${directory.path}/Documents');
              if (!await directory.exists()) {
                await directory.create(recursive: true);
              }
            }
          }
        } catch (e) {
          directory = await getApplicationDocumentsDirectory();
        }
      } else {
        directory = await getApplicationDocumentsDirectory();
      }

      if (directory == null) {
        throw Exception('Dosya kaydetme klasörü bulunamadı!');
      }

      final timestamp = DateTime.now().millisecondsSinceEpoch;
      final fileName = 'posture_data_$timestamp.json';
      final file = File('${directory.path}/$fileName');

      final jsonData = labeledDataList.map((data) => data.toJson()).toList();
      await file.writeAsString(jsonEncode(jsonData));

      print("Dosya kaydedildi: ${file.path}");

      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Dosya kaydedildi: $fileName\nKonum: ${directory.path}'),
            backgroundColor: Colors.green,
            duration: Duration(seconds: 4),
            action: SnackBarAction(
              label: 'Tamam',
              onPressed: () {},
            ),
          ),
        );
      }
    } catch (e) {
      print('Veri kaydetme hatası: $e');
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Kaydetme hatası: $e'),
            backgroundColor: Colors.red,
            duration: Duration(seconds: 3),
          ),
        );
      }
    }
  }


  Future<void> loadPreviousData() async {
    try {
      Directory? directory;

      if (Platform.isAndroid) {
        try {
          directory = Directory('/storage/emulated/0/Download/Kodgem');
          if (!await directory.exists()) {
            final extDir = await getExternalStorageDirectory();
            if (extDir != null) {
              directory = Directory('${extDir.path}/Documents');
            } else {
              directory = await getApplicationDocumentsDirectory();
            }
          }
        } catch (e) {
          directory = await getApplicationDocumentsDirectory();
        }
      } else {
        directory = await getApplicationDocumentsDirectory();
      }

      final files = await directory.list().toList();
      final postureFiles = files
          .where((file) => file is File && file.path.contains('posture_data_'))
          .cast<File>()
          .toList();

      if (postureFiles.isEmpty) {
        print('Önceki veri dosyası bulunamadı.');
        return;
      }

      postureFiles.sort((a, b) => b.path.compareTo(a.path));
      final latestFile = postureFiles.first;

      final jsonString = await latestFile.readAsString();
      final jsonList = jsonDecode(jsonString) as List;

      setState(() {
        labeledDataList = jsonList.map((json) => LabeledData.fromJson(json)).toList();
      });

      print('${labeledDataList.length} adet önceki veri yüklendi.');
    } catch (e) {
      print('Veri yükleme hatası: $e');
    }
  }


  Widget buildTimerWidget() {
    final minutes = _elapsedTime.inMinutes;
    final seconds = _elapsedTime.inSeconds % 60;

    return Container(
      padding: EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      margin: EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      decoration: BoxDecoration(
        color: Colors.blue[50],
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: Colors.blue[200]!, width: 1),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'Oturum Süresi',
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: Colors.blue[700],
                ),
              ),
              Text(
                '${minutes.toString().padLeft(2, '0')}:${seconds.toString().padLeft(2, '0')}',
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.bold,
                  color: Colors.blue[800],
                ),
              ),
            ],
          ),
          Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Text(
                'Bu Oturumda',
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w500,
                  color: Colors.blue[700],
                ),
              ),
              Text(
                '$_sessionLabelCount etiket',
                style: TextStyle(
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                  color: Colors.blue[800],
                ),
              ),
            ],
          ),
          ElevatedButton.icon(
            onPressed: () {
              resetTimer();
              ScaffoldMessenger.of(context).showSnackBar(
                SnackBar(
                  content: Text('Oturum süresi sıfırlandı!'),
                  backgroundColor: Colors.blue,
                  duration: Duration(seconds: 2),
                ),
              );
            },
            icon: Icon(Icons.refresh, size: 18),
            label: Text('Sıfırla'),
            style: ElevatedButton.styleFrom(
              backgroundColor: Colors.blue[100],
              foregroundColor: Colors.blue[800],
              padding: EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              textStyle: TextStyle(fontSize: 12),
            ),
          ),
        ],
      ),
    );
  }

  // İstatistik gösterimi
  Widget buildStatistics() {
    Map<PostureLabel, int> labelCounts = {};
    for (var label in PostureLabel.values) {
      labelCounts[label] = labeledDataList.where((data) => data.label == label).length;
    }

    return Container(
      padding: EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text('Toplanan Veri İstatistikleri', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
          SizedBox(height: 8),
          Wrap(
            spacing: 10,
            children: PostureLabel.values.map((label) {
              final count = labelCounts[label] ?? 0;
              return Chip(
                label: Text('${label.displayName}: $count'),
                backgroundColor: label.color.withOpacity(0.2),
                side: BorderSide(color: label.color),
              );
            }).toList(),
          ),
          SizedBox(height: 16),
          Text('Toplam Kayıt: ${labeledDataList.length}',
              style: TextStyle(fontWeight: FontWeight.bold)),
        ],
      ),
    );
  }

  LineChartData buildChart() {
    if (xData.isEmpty) return LineChartData();

    final minX = xData.first.x;
    final maxX = xData.last.x;
    final timeRange = maxX - minX;

    final allYValues = [...xData.map((e) => e.y), ...yData.map((e) => e.y), ...zData.map((e) => e.y)];
    final minY = allYValues.reduce((a, b) => a < b ? a : b) - 1;
    final maxY = allYValues.reduce((a, b) => a > b ? a : b) + 1;

    return LineChartData(
      gridData: FlGridData(
        show: true,
        drawHorizontalLine: true,
        drawVerticalLine: true,
        horizontalInterval: (maxY - minY) / 5,
        verticalInterval: timeRange > 10 ? timeRange / 5 : 2,
        getDrawingHorizontalLine: (value) => FlLine(
          color: Colors.grey.withOpacity(0.3),
          strokeWidth: 1,
        ),
        getDrawingVerticalLine: (value) => FlLine(
          color: Colors.grey.withOpacity(0.3),
          strokeWidth: 1,
        ),
      ),
      titlesData: FlTitlesData(
        leftTitles: AxisTitles(
          sideTitles: SideTitles(
            showTitles: true,
            reservedSize: 60,
            interval: (maxY - minY) / 5,
            getTitlesWidget: (value, meta) {
              return Text(
                  value.toStringAsFixed(1),
                  style: TextStyle(fontSize: 11, fontWeight: FontWeight.w500)
              );
            },
          ),
        ),
        bottomTitles: AxisTitles(
          sideTitles: SideTitles(
            showTitles: true,
            reservedSize: 40,
            interval: timeRange > 10 ? timeRange / 4 : 2,
            getTitlesWidget: (value, meta) {
              return Padding(
                padding: EdgeInsets.only(top: 8),
                child: Text(
                    '${value.toStringAsFixed(0)}s',
                    style: TextStyle(fontSize: 10, fontWeight: FontWeight.w500)
                ),
              );
            },
          ),
        ),
        rightTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
        topTitles: AxisTitles(sideTitles: SideTitles(showTitles: false)),
      ),
      borderData: FlBorderData(
        show: true,
        border: Border.all(color: Colors.grey.withOpacity(0.5), width: 1),
      ),
      minX: minX,
      maxX: maxX,
      minY: minY,
      maxY: maxY,
      lineBarsData: [
        LineChartBarData(
          spots: xData,
          isCurved: true,
          curveSmoothness: 0.3,
          color: Colors.red,
          barWidth: 3,
          dotData: FlDotData(show: false),
          belowBarData: BarAreaData(
            show: true,
            color: Colors.red.withOpacity(0.1),
          ),
        ),
        LineChartBarData(
          spots: yData,
          isCurved: true,
          curveSmoothness: 0.3,
          color: Colors.green,
          barWidth: 3,
          dotData: FlDotData(show: false),
          belowBarData: BarAreaData(
            show: true,
            color: Colors.green.withOpacity(0.1),
          ),
        ),
        LineChartBarData(
          spots: zData,
          isCurved: true,
          curveSmoothness: 0.3,
          color: Colors.blue,
          barWidth: 3,
          dotData: FlDotData(show: false),
          belowBarData: BarAreaData(
            show: true,
            color: Colors.blue.withOpacity(0.1),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Postür Analizi - Manuel Etiketleme'),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        actions: [
          IconButton(
            icon: Icon(Icons.save),
            onPressed: saveDataToFile,
            tooltip: 'Verileri Kaydet',
          ),
          IconButton(
            icon: Icon(Icons.clear_all),
            onPressed: () {
              setState(() {
                xData.clear();
                yData.clear();
                zData.clear();
                timeStamps.clear();
                tempLabeledDataList.clear(); // Geçici listeyi de temizle
                startTime = null;
              });
            },
            tooltip: 'Grafiği Temizle',
          ),
        ],
      ),
      body: Column(
        children: [
          // Zamanlayıcı Widget'ı
          buildTimerWidget(),

          // Anlık değerler ve hızlı etiketleme butonları
          Container(
            padding: EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: Colors.grey[100],
              border: Border(bottom: BorderSide(color: Colors.grey[300]!)),
            ),
            child: Column(
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                  children: [
                    Column(
                      children: [
                        Text('X', style: TextStyle(fontWeight: FontWeight.bold, color: Colors.red, fontSize: 16)),
                        Text('${currentX.toStringAsFixed(3)}', style: TextStyle(fontSize: 18)),
                      ],
                    ),
                    Column(
                      children: [
                        Text('Y', style: TextStyle(fontWeight: FontWeight.bold, color: Colors.green, fontSize: 16)),
                        Text('${currentY.toStringAsFixed(3)}', style: TextStyle(fontSize: 18)),
                      ],
                    ),
                    Column(
                      children: [
                        Text('Z', style: TextStyle(fontWeight: FontWeight.bold, color: Colors.blue, fontSize: 16)),
                        Text('${currentZ.toStringAsFixed(3)}', style: TextStyle(fontSize: 18)),
                      ],
                    ),
                  ],
                ),
                SizedBox(height: 16),
                Text('Hızlı Etiketleme', style: TextStyle(fontWeight: FontWeight.bold)),
                SizedBox(height: 8),
                Wrap(
                  spacing: 8,
                  children: [
                    ElevatedButton(
                      onPressed: () => addLabel(PostureLabel.normal),
                      style: ElevatedButton.styleFrom(backgroundColor: PostureLabel.normal.color),
                      child: Text('Normal'),
                    ),
                    ElevatedButton(
                      onPressed: () => addLabel(PostureLabel.hunch),
                      style: ElevatedButton.styleFrom(backgroundColor: PostureLabel.hunch.color),
                      child: Text('Kambur'),
                    ),
                    ElevatedButton(
                      onPressed: () => addLabel(PostureLabel.slouch),
                      style: ElevatedButton.styleFrom(backgroundColor: PostureLabel.slouch.color),
                      child: Text('Eğik'),
                    ),
                  ],
                ),
              ],
            ),
          ),

          // Grafik
          Expanded(
            flex: 2,
            child: Padding(
              padding: EdgeInsets.all(16.0),
              child: xData.isEmpty
                  ? Center(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 16),
                    Text('Sensör verileri bekleniyor...'),
                  ],
                ),
              )
                  : Column(
                children: [
                  // Grafik başlığı ve legend
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                    children: [
                      Row(
                        children: [
                          Container(width: 16, height: 3, color: Colors.red),
                          SizedBox(width: 4),
                          Text('X Ekseni', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                        ],
                      ),
                      Row(
                        children: [
                          Container(width: 16, height: 3, color: Colors.green),
                          SizedBox(width: 4),
                          Text('Y Ekseni', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                        ],
                      ),
                      Row(
                        children: [
                          Container(width: 16, height: 3, color: Colors.blue),
                          SizedBox(width: 4),
                          Text('Z Ekseni', style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold)),
                        ],
                      ),
                    ],
                  ),
                  SizedBox(height: 16),
                  // Grafik
                  Expanded(child: LineChart(buildChart())),
                ],
              ),
            ),
          ),

          // İstatistikler
          if (labeledDataList.isNotEmpty)
            Expanded(
              flex: 1,
              child: SingleChildScrollView(
                child: buildStatistics(),
              ),
            ),
        ],
      ),

      // Floating Action Button - Son verileri dışa aktar
      floatingActionButton: FloatingActionButton.extended(
        onPressed: () async {
          await saveDataToFile();
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(
              content: Text('Toplam ${labeledDataList.length} veri kaydedildi!'),
              backgroundColor: Colors.green,
            ),
          );
        },
        icon: Icon(Icons.download),
        label: Text('Dışa Aktar'),
      ),
    );
  }

  @override
  void dispose() {
    _timer?.cancel();
    dataSubscription.cancel();
    super.dispose();
  }
}