# Real-time Object Detection with YOLOv8

This project implements real-time object detection using YOLOv8, a state-of-the-art object detection model. The program uses your webcam to detect objects in real-time and displays the results with bounding boxes and labels.

## Requirements

- Python 3.8 or higher
- Webcam
- Required Python packages (listed in requirements.txt)

## Installation

1. Clone this repository
2. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Run the object detection script:
```bash
python object_detection.py
```

2. The program will:
   - Open your webcam
   - Start detecting objects in real-time
   - Display the results with bounding boxes and labels
   - Press 'q' to quit the program

## Features

- Real-time object detection using YOLOv8
- Support for multiple object classes
- Bounding box visualization
- Object class labels
- Confidence scores

## Notes

- The program uses the YOLOv8n (nano) model by default, which is the fastest but less accurate version
- For better accuracy, you can use other YOLOv8 models like 'yolov8s.pt', 'yolov8m.pt', or 'yolov8l.pt'
- Make sure you have a working webcam connected to your computer 