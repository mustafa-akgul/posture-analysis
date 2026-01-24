import 'package:flutter/material.dart';
import 'package:flutter_blue_plus/flutter_blue_plus.dart';
import 'package:permission_handler/permission_handler.dart';
import 'data_page.dart';

class ScanPage extends StatefulWidget {
  @override
  _ScanPageState createState() => _ScanPageState();
}

class _ScanPageState extends State<ScanPage> {
  List<BluetoothDevice> devicesList = [];
  bool isScanning = false;

  @override
  void initState() {
    super.initState();
    checkPermissions();
  }

  Future<void> checkPermissions() async {
    Map<Permission, PermissionStatus> statuses = await [
      Permission.bluetoothScan,
      Permission.bluetoothConnect,
      Permission.location,
    ].request();

    if (statuses[Permission.bluetoothScan]!.isDenied ||
        statuses[Permission.bluetoothConnect]!.isDenied ||
        statuses[Permission.location]!.isDenied) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Bluetooth permissions required!')),
      );
    }
  }

  Future<void> scanDevices() async {
    if (isScanning) return;

    setState(() {
      isScanning = true;
      devicesList.clear();
    });

    // Check if Bluetooth is enabled
    if (await FlutterBluePlus.isOn == false) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Please turn on Bluetooth!')),
      );
      setState(() {
        isScanning = false;
      });
      return;
    }

    // Tarama başlat
    FlutterBluePlus.scanResults.listen((results) {
      for (ScanResult r in results) {
        if (!devicesList.contains(r.device) && r.device.name.isNotEmpty) {
          setState(() {
            devicesList.add(r.device);
          });
        }
      }
    });

    await FlutterBluePlus.startScan(timeout: Duration(seconds: 10));

    setState(() {
      isScanning = false;
    });
  }

  Future<void> connectToDevice(BluetoothDevice device) async {
    try {
      showDialog(
        context: context,
        barrierDismissible: false,
        builder: (context) => AlertDialog(
          content: Row(
            children: [
              CircularProgressIndicator(),
              SizedBox(width: 20),
              Text('Connecting...'),
            ],
          ),
        ),
      );

      await device.connect();
      Navigator.pop(context);

      navigateToDataPage(device);
    } catch (e) {
      Navigator.pop(context);
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Connection error: $e')),
      );
    }
  }

  void navigateToDataPage(BluetoothDevice device) {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (context) => DataPage(device: device),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('BLE Device Scan'),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
      ),
      body: Column(
        children: [
          Padding(
            padding: EdgeInsets.all(16.0),
            child: ElevatedButton(
              onPressed: isScanning ? null : scanDevices,
              child: Text(isScanning ? 'Scanning...' : 'Scan Devices'),
            ),
          ),
          if (isScanning)
            LinearProgressIndicator(),
          Expanded(
            child: devicesList.isEmpty
                ? Center(
              child: Text(
                isScanning
                    ? 'Searching for devices...'
                    : 'Start scanning',
                style: TextStyle(fontSize: 16),
              ),
            )
                : ListView.builder(
              itemCount: devicesList.length,
              itemBuilder: (context, index) {
                BluetoothDevice device = devicesList[index];
                return Card(
                  margin: EdgeInsets.symmetric(horizontal: 16, vertical: 4),
                  child: ListTile(
                    title: Text(
                      device.name.isNotEmpty ? device.name : 'Unknown Device',
                      style: TextStyle(fontWeight: FontWeight.bold),
                    ),
                    subtitle: Text(device.id.toString()),
                    leading: Icon(Icons.bluetooth),
                    trailing: ElevatedButton(
                      onPressed: () => connectToDevice(device),
                      child: Text('Connect'),
                    ),
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
