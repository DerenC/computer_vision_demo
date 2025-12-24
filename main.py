from ultralytics import YOLO

import cv2

TARGET_CLASSES = {
    # "person",     # 
    "backpack",     # detected
    "umbrella",     # detected
    "tie",          # 
    "bottle",       # detected
    "cup",          # mug sometimes detected
    "fork",         # detected
    "knife",        # 
    "spoon",        # detected only in bird eye view
    "bowl",         # 
    "clock",        # 
    "chair",        # 
    "laptop",       # detected
    "mouse",        # detected only in bird eye view
    "remote",       # mostly as cell phone, seldom as remote
    "cell phone",   # detected
    "book",         # detected
    "hair drier",   # hardly detected
    "toothbrush",   # 
    "tv",           # 
    "scissors",     # detected
    "teddy bear",   # detected
}   # Please follow class name from https://gist.github.com/rcland12/dc48e1963268ff98c8b2c4543e7a9be8

def capitalise(cls_name):
    return cls_name.capitalize() if len(cls_name) > 2 else cls_name.upper()



model = YOLO("models/yolo11n.pt")

capture = cv2.VideoCapture(0)

while True:
    success, frame = capture.read()

    if not success:
        print("Error reading the camera")
        break

    results = model(frame, conf=0.5, verbose=False)

    result = results[0]

    # result.boxes       # Bounding boxes
    # result.masks       # Segmentation task
    # result.keypoints

    for box in result.boxes:
        cls_idx = int(box.cls[0])
        cls_name = model.names[cls_idx].lower()
        cls_conf_score = round(float(box.conf[0]), 2)

        if cls_name in TARGET_CLASSES:
            xyxy = box.xyxy[0].tolist() # [x1, y1, x2, y2]

            x1, y1, x2, y2 = map(int, xyxy)

            box_color = (0, 0, 255) # currently red color
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

            cv2.putText(frame, f"{capitalise(cls_name)}:{cls_conf_score}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 2)

    cv2.imshow("OBJECT DETECTION", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()
