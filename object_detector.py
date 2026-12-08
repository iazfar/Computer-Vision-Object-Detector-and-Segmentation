import cv2
import csv
import os
import time
import torch
from collections import Counter
from ultralytics import YOLO


# -------------------- Model and camera setup --------------------

use_cuda = torch.cuda.is_available()
device = 0 if use_cuda else "cpu"

model = YOLO("yolo11n-seg.pt")

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError(
        "Could not open the webcam. Check camera access or try camera index 1."
    )

project_folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(project_folder, "yolo_performance_results.csv")

frame_number = 0
performance_records = []

print(f"Running YOLO segmentation on: {device}")
print("Press Q in the detection window to stop.")


# -------------------- Shape classification --------------------

def classify_shape(contour):
    """Classify a contour using its polygon approximation and pixel bounds."""
    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return "Unknown"

    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approx)

    x, y, width, height = cv2.boundingRect(contour)

    if vertices == 3:
        return "Triangle"

    if vertices == 4:
        aspect_ratio = width / float(height)

        if 0.90 <= aspect_ratio <= 1.10:
            return "Square"
        return "Rectangle"

    if vertices >= 5:
        area = cv2.contourArea(contour)
        circularity = (4 * 3.14159 * area) / (perimeter * perimeter)

        if circularity > 0.80:
            return "Circle"

    return "Other"


try:
    while True:
        frame_start_time = time.perf_counter()

        success, frame = camera.read()
        if not success:
            print("Could not read a frame from the webcam.")
            break

        frame_number += 1
        annotated_frame = frame.copy()

        # -------------------- Gaussian blur + adaptive threshold --------------------

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        adaptive_threshold = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2
        )

        # Extract contours from the thresholded image.
        contours, _ = cv2.findContours(
            adaptive_threshold,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        shape_counts = Counter()

        for contour in contours:
            area = cv2.contourArea(contour)

            # Ignore tiny contours caused by image noise.
            if area < 500:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            shape_name = classify_shape(contour)
            shape_counts[shape_name] += 1

            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + width, y + height),
                (0, 255, 255),
                2
            )

            cv2.putText(
                annotated_frame,
                shape_name,
                (x, max(y - 7, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

        # -------------------- YOLO object segmentation --------------------

        results = model.predict(
            source=frame,
            imgsz=416,
            conf=0.35,
            device=device,
            half=use_cuda,
            verbose=False
        )

        result = results[0]

        # Draw YOLO boxes, labels, and segmentation masks.
        yolo_annotated = result.plot()

        # Use YOLO's annotated output as the base so its masks remain visible.
        annotated_frame = yolo_annotated

        # Re-draw OpenCV contour boxes and labels over the YOLO output.
        for contour in contours:
            if cv2.contourArea(contour) < 500:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            shape_name = classify_shape(contour)

            cv2.rectangle(
                annotated_frame,
                (x, y),
                (x + width, y + height),
                (0, 255, 255),
                2
            )

            cv2.putText(
                annotated_frame,
                shape_name,
                (x, max(y - 7, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2
            )

        # Count YOLO-detected classes for the dynamic text vector.
        class_counts = Counter()

        if result.boxes is not None and result.boxes.cls is not None:
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for class_id in class_ids:
                class_name = model.names.get(class_id, str(class_id))
                class_counts[class_name] += 1

        # -------------------- Frame-by-frame performance metrics --------------------

        processing_time_ms = (
            time.perf_counter() - frame_start_time
        ) * 1000

        fps = (
            1000.0 / processing_time_ms
            if processing_time_ms > 0
            else 0.0
        )

        yolo_count_text = "YOLO: " + (
            " | ".join(
                f"{name}: {count}"
                for name, count in sorted(class_counts.items())
            )
            if class_counts
            else "No objects detected"
        )

        shape_count_text = "Shapes: " + (
            " | ".join(
                f"{name}: {count}"
                for name, count in sorted(shape_counts.items())
            )
            if shape_counts
            else "No contours"
        )

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f} | Processing: {processing_time_ms:.1f} ms",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            yolo_count_text[:100],
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            shape_count_text[:100],
            (10, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            2
        )

        performance_records.append([
            frame_number,
            round(processing_time_ms, 3),
            round(fps, 3),
            sum(class_counts.values()),
            "; ".join(
                f"{name}:{count}"
                for name, count in sorted(class_counts.items())
            ),
            sum(shape_counts.values()),
            "; ".join(
                f"{name}:{count}"
                for name, count in sorted(shape_counts.items())
            )
        ])

        cv2.imshow("YOLO Segmentation and OpenCV Shape Pipeline", annotated_frame)

        # Optional: view the adaptive-threshold image in a second window.
        cv2.imshow("Adaptive Threshold", adaptive_threshold)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "Frame",
            "Processing_Time_ms",
            "FPS",
            "YOLO_Detected_Objects",
            "YOLO_Class_Counts",
            "OpenCV_Contours",
            "OpenCV_Shape_Counts"
        ])
        writer.writerows(performance_records)

    print("Webcam processing stopped.")
    print("Performance results saved to:", csv_path)
    print("Frames processed:", len(performance_records))