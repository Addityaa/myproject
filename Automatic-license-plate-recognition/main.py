from ultralytics import YOLO
import cv2
import sys
import numpy as np
from util import get_car, read_license_plate, write_csv
sys.path.append(r"")

from sort import *

results = {}

mot_tracker = Sort()

# Load models
coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO(r"C:\Users\satya\OneDrive\Desktop\madhuvan\numberplatedata\license_plate_detector.pt")

# Load video
cap = cv2.VideoCapture(r"C:\Users\satya\OneDrive\Desktop\madhuvan\numberplatedata\samplevideo.mp4.mp4")

# Vehicle class IDs in COCO dataset
vehicles = [2, 3, 5, 7]  

frame_number = -1
while True:
    frame_number += 1
    ret, frame = cap.read()
    if not ret:
        break  # Stop after video over

    results[frame_number] = {}

    # Detect vehicles
    detections = coco_model(frame)[0]
    detections_ = []
    for detection in detections.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = detection
        if int(class_id) in vehicles:
            detections_.append([x1, y1, x2, y2, score])

    # Track vehicles
    track_ids = mot_tracker.update(np.asarray(detections_))

    # Detect license plates
    license_plates = license_plate_detector(frame)[0]
    for license_plate in license_plates.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = license_plate

        # Assign license plate to a vehicle
        xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, track_ids)

        if car_id == -1:
            continue  # Skip if no matching car found

        # Crop and process the license plate
        license_plate_crop = frame[int(y1): int(y2), int(x1): int(x2), :]
        license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
        _, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)

        # Read license plate text
        license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)

        if license_plate_text:
            results[frame_number][car_id] = {
                'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                'license_plate': {
                    'bbox': [x1, y1, x2, y2],
                    'text': license_plate_text,
                    'bbox_score': score,
                    'text_score': license_plate_text_score
                }
            }

    # Uncomment below lines if you want to see the cropped images
    cv2.imshow('Thresholded License Plate', license_plate_crop_thresh)
    cv2.waitKey(1)  # Continue processing

# Write results to CSV
write_csv(results, r'C:\Users\satya\OneDrive\Desktop\madhuvan\numberplatedata\test.csv')

cap.release()
cv2.destroyAllWindows()
