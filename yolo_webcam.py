import cv2
from ultralytics import YOLO


model = YOLO("yolo11n.pt")  


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot read frame")
        break

    
    results = model(frame)

    
    for r in results:
        boxes = r.boxes
        for box in boxes:
           
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            cls_id = int(box.cls[0].cpu().numpy())
            class_name = model.names[cls_id]

            conf = float(box.conf[0].cpu().numpy())

        
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{class_name} {conf:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
    cv2.imshow("Object Detection", frame)

   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()