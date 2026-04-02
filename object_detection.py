import cv2
from ultralytics import YOLO
import numpy as np
from collections import defaultdict

def main():
    model = YOLO('yolov8n.pt')
    hand_model = YOLO('yolov8s.pt')
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Starting real-time object detection...")
    print("Press 'q' to quit")
    
    cv2.namedWindow('Real-time Object Detection', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Real-time Object Detection', 800, 600)
    CONFIDENCE_THRESHOLD = 0.5
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame")
            break
        
        hand_frame = frame.copy()
        results = model(frame, conf=CONFIDENCE_THRESHOLD)
        hand_results = hand_model(hand_frame, conf=CONFIDENCE_THRESHOLD)
        result = results[0]
        hand_result = hand_results[0]
        annotated_frame = result.plot()
        frame_counts = defaultdict(int)
        
        for box in result.boxes:
            confidence = float(box.conf[0])
            if confidence > CONFIDENCE_THRESHOLD:
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                frame_counts[class_name] += 1
        
        for box in hand_result.boxes:
            confidence = float(box.conf[0])
            if confidence > CONFIDENCE_THRESHOLD:
                class_id = int(box.cls[0])
                class_name = hand_result.names[class_id]
                if class_name == 'hand':
                    frame_counts['fingers'] = 5
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, 'Hand', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        y_offset = 50
        cv2.putText(annotated_frame, "Current Frame Counts:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
        y_offset += 50
        sorted_counts = sorted(frame_counts.items(), key=lambda x: x[1], reverse=True)
        
        for class_name, count in sorted_counts:
            text = f"{class_name}: {count}"
            cv2.putText(annotated_frame, text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            y_offset += 40
        
        cv2.imshow('Real-time Object Detection', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 