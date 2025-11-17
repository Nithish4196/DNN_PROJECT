from ultralytics import YOLO
import cv2
import numpy as np

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# Load video
cap = cv2.VideoCapture("videos/conveyor belt video_1.webm")

# Counting line
line_y = 300
counted_ids = set()
counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, tracker="bytetrack.yaml", persist=True)

    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 255, 255), 3)

    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            obj_id = int(box.id[0]) if box.id is not None else None

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            cv2.rectangle(frame, 
                          (int(x1), int(y1)), 
                          (int(x2), int(y2)), 
                          (255, 0, 0), 2)

            # Count when crossing
            if cy > line_y - 5 and cy < line_y + 5:
                if obj_id not in counted_ids:
                    counter += 1
                    counted_ids.add(obj_id)

    cv2.putText(frame, f"Count: {counter}", 
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                1.5, (0, 255, 0), 3)

    cv2.imshow("Object Counting", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("\n========== FINAL RESULT ==========")
print(f"Total Objects Counted: {counter}")
print("=================================\n")
