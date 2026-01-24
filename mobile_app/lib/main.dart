// main.dart
import 'package:flutter/material.dart';
import 'pages/scan_page.dart';

void main() {
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Posture Analysis App',
      theme: ThemeData(
        primarySwatch: Colors.blue,
        useMaterial3: true,
      ),
      home: ScanPage(),
      debugShowCheckedModeBanner: false,
    );
  }
}
