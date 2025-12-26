import cv2
from ultralytics import YOLO

# Load YOLOv8 model (you can use 'yolov8n.pt', 'yolov8s.pt', etc.)
model = YOLO('yolov8n.pt')  # Replace with your preferred model

def detect_objects(frame):
    results = model(frame)
    annotated_frame = results[0].plot()
    return annotated_frame, results[0].boxes.data

def run_detection(source=0):
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Error: Cannot open video source.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated_frame, boxes = detect_objects(frame)

        # Optional: Print detected classes and confidence
        for box in boxes:
            cls_id = int(box[5])
            conf = float(box[4])
            print(f"Detected class {cls_id} with confidence {conf:.2f}")

        cv2.imshow('YOLOv8 Detection', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection()  # Use 0 for webcam, or provide video file path
