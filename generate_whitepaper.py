
import os
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    PageBreak, Table, TableStyle
)

# -------------------------------------------------
# Configuration
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_FILE = os.path.join(BASE_DIR, "yolo_performance_results.csv")
FPS_GRAPH = os.path.join(BASE_DIR, "fps_graph.png")
TIME_GRAPH = os.path.join(BASE_DIR, "processing_time_graph.png")
OUTPUT_PDF = os.path.join(BASE_DIR, "Computer_Vision_Performance_Whitepaper.pdf")

if not os.path.exists(CSV_FILE):
    raise FileNotFoundError("yolo_performance_results.csv was not found.")

data = pd.read_csv(CSV_FILE)

required_columns = [
    "Processing_Time_ms",
    "FPS",
    "YOLO_Detected_Objects",
    "OpenCV_Contours",
    "YOLO_Class_Counts",
    "OpenCV_Shape_Counts"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Missing CSV column: {column}")

# -------------------------------------------------
# Calculate actual performance metrics
# -------------------------------------------------

total_frames = len(data)
avg_time = data["Processing_Time_ms"].mean()
median_time = data["Processing_Time_ms"].median()
min_time = data["Processing_Time_ms"].min()
max_time = data["Processing_Time_ms"].max()
avg_fps = data["FPS"].mean()
min_fps = data["FPS"].min()
max_fps = data["FPS"].max()
avg_objects = data["YOLO_Detected_Objects"].mean()
avg_contours = data["OpenCV_Contours"].mean()

person_frames = data["YOLO_Class_Counts"].fillna("").str.contains(
    "person:", regex=False
).sum()

# -------------------------------------------------
# PDF setup
# -------------------------------------------------

doc = SimpleDocTemplate(
    OUTPUT_PDF,
    pagesize=A4,
    rightMargin=55,
    leftMargin=55,
    topMargin=55,
    bottomMargin=55
)

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="CoverTitle",
    parent=styles["Title"],
    fontSize=23,
    leading=30,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#17365D"),
    spaceAfter=20
))

styles.add(ParagraphStyle(
    name="SectionHeading",
    parent=styles["Heading1"],
    fontSize=16,
    leading=21,
    textColor=colors.HexColor("#17365D"),
    spaceBefore=10,
    spaceAfter=12
))

styles.add(ParagraphStyle(
    name="SubHeading",
    parent=styles["Heading2"],
    fontSize=12,
    leading=16,
    textColor=colors.HexColor("#2874A6"),
    spaceBefore=8,
    spaceAfter=6
))

styles.add(ParagraphStyle(
    name="BodyCustom",
    parent=styles["BodyText"],
    fontSize=9.5,
    leading=15,
    spaceAfter=9
))

story = []

def add_paragraph(text):
    story.append(Paragraph(text, styles["BodyCustom"]))

def add_heading(text):
    story.append(Paragraph(text, styles["SectionHeading"]))

def add_subheading(text):
    story.append(Paragraph(text, styles["SubHeading"]))

def add_bullet(text):
    add_paragraph("&bull; " + text)

def add_page_number(canvas, document):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(55, 30, "Computer Vision Object Detector - Performance Whitepaper")
    canvas.drawRightString(A4[0] - 55, 30, f"Page {document.page}")
    canvas.restoreState()

# -------------------------------------------------
# Page 1: Cover and Abstract
# -------------------------------------------------

story.append(Spacer(1, 1.0 * inch))
story.append(Paragraph(
    "COMPUTER VISION<br/>OBJECT DETECTOR",
    styles["CoverTitle"]
))
story.append(Paragraph(
    "Performance Evaluation and Frame-by-Frame Segmentation Pipeline",
    styles["Heading2"]
))
story.append(Spacer(1, 0.5 * inch))

cover_info = [
    ["Project", "Mini Project - Computer Vision Object Detector"],
    ["Program", "Progree Artificial Intelligence Internship Program"],
    ["Task", "Task 4"],
    ["Evaluation Frames", str(total_frames)],
    ["Average FPS", f"{avg_fps:.2f}"],
    ["Average Processing Time", f"{avg_time:.2f} ms"]
]

cover_table = Table(cover_info, colWidths=[2.0 * inch, 3.7 * inch])
cover_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#DCE6F1")),
    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#17365D")),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
    ("FONTSIZE", (0, 0), (-1, -1), 9),
    ("PADDING", (0, 0), (-1, -1), 9),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
]))
story.append(cover_table)

story.append(Spacer(1, 0.5 * inch))
add_heading("Abstract")
add_paragraph(
    "This project implements a computer vision pipeline that combines "
    "YOLO-based object detection with OpenCV image processing and contour "
    "analysis. The system processes webcam frames, detects objects, applies "
    "Gaussian filtering and adaptive thresholding, extracts contours, "
    "classifies basic geometric shapes, and displays detection information "
    "in real time."
)
add_paragraph(
    f"Performance was evaluated over {total_frames} recorded frames. "
    f"The measured average processing time was {avg_time:.2f} milliseconds "
    f"and the average frame rate was {avg_fps:.2f} FPS."
)

story.append(PageBreak())

# -------------------------------------------------
# Page 2: Project Overview and Methodology
# -------------------------------------------------

add_heading("1. Project Overview")
add_paragraph(
    "The objective is to develop a real-time computer vision application "
    "capable of identifying objects from a webcam stream and analyzing "
    "their visual boundaries. The project combines a trained object "
    "detection model with traditional image-processing techniques."
)

add_subheading("Project Objectives")
add_bullet("Perform real-time object detection using a YOLO model.")
add_bullet("Apply Gaussian filtering to reduce image noise.")
add_bullet("Use adaptive thresholding to produce binary images.")
add_bullet("Extract contours from processed frames.")
add_bullet("Classify basic shapes using contour approximation and bounding boxes.")
add_bullet("Display object counts, labels, and performance information.")
add_bullet("Record frame-by-frame performance metrics in a CSV file.")

add_heading("2. Technologies and Libraries")
tech_data = [
    ["Technology", "Purpose"],
    ["Python", "Main programming language"],
    ["OpenCV", "Image processing, webcam input, contours and display"],
    ["Ultralytics YOLO", "Deep-learning object detection and segmentation model"],
    ["NumPy", "Numerical and array operations"],
    ["Pandas", "Performance data analysis"],
    ["Matplotlib", "Performance graph generation"],
    ["ReportLab", "PDF whitepaper generation"]
]
tech_table = Table(tech_data, colWidths=[1.7 * inch, 4.0 * inch])
tech_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 7),
    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ("VALIGN", (0, 0), (-1, -1), "TOP")
]))
story.append(tech_table)

story.append(PageBreak())

# -------------------------------------------------
# Page 3: Technical Pipeline
# -------------------------------------------------

add_heading("3. System Architecture and Processing Pipeline")

add_paragraph(
    "The application follows a sequential frame-processing workflow. "
    "Each frame captured from the webcam is processed by both the "
    "deep-learning detector and the OpenCV image-processing pipeline."
)

pipeline = [
    ["Stage", "Operation"],
    ["1. Frame Capture", "Capture an image from the webcam."],
    ["2. Preprocessing", "Apply Gaussian blur to reduce noise."],
    ["3. Thresholding", "Use adaptive thresholding to create a binary image."],
    ["4. Contour Extraction", "Find external contours in the processed image."],
    ["5. Shape Classification", "Approximate contours and inspect bounding-box dimensions."],
    ["6. Object Detection", "Run YOLO inference on the webcam frame."],
    ["7. Visualization", "Display object labels, counts, and processing information."],
    ["8. Metric Logging", "Save frame timing, FPS, detections, and contour counts."]
]

pipeline_table = Table(pipeline, colWidths=[1.55 * inch, 4.15 * inch])
pipeline_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 7),
    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ("VALIGN", (0, 0), (-1, -1), "TOP")
]))
story.append(pipeline_table)

add_subheading("YOLO Object Detection")
add_paragraph(
    "The YOLO model performs inference on webcam frames and returns "
    "detected object classes and confidence-based predictions. The "
    "application records the number of detections and class counts "
    "for each processed frame."
)

add_subheading("OpenCV Contour and Shape Analysis")
add_paragraph(
    "Gaussian filtering and adaptive thresholding prepare the image "
    "for contour extraction. Contour approximation and bounding-box "
    "properties are then used to identify basic geometric categories "
    "such as squares, rectangles, triangles, and other shapes."
)

add_paragraph(
    "These geometric classifications are based on image boundaries and "
    "should not be interpreted as semantic object recognition."
)

story.append(PageBreak())

# -------------------------------------------------
# Page 4: Performance Results
# -------------------------------------------------

add_heading("4. Performance Evaluation")

add_paragraph(
    f"The system recorded {total_frames} frames during the evaluation. "
    "The following table summarizes the measured results from the "
    "generated performance CSV."
)

metrics = [
    ["Metric", "Measured Result"],
    ["Frames Recorded", str(total_frames)],
    ["Average FPS", f"{avg_fps:.2f}"],
    ["Minimum FPS", f"{min_fps:.2f}"],
    ["Maximum FPS", f"{max_fps:.2f}"],
    ["Average Processing Time", f"{avg_time:.2f} ms"],
    ["Median Processing Time", f"{median_time:.2f} ms"],
    ["Minimum Processing Time", f"{min_time:.2f} ms"],
    ["Maximum Processing Time", f"{max_time:.2f} ms"],
    ["Average YOLO Detections", f"{avg_objects:.2f} per frame"],
    ["Average OpenCV Contours", f"{avg_contours:.2f} per frame"]
]

metrics_table = Table(metrics, colWidths=[3.0 * inch, 2.7 * inch])
metrics_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 7),
    ("FONTSIZE", (0, 0), (-1, -1), 8.5)
]))
story.append(metrics_table)

add_subheading("Performance Interpretation")
add_paragraph(
    f"The average frame rate was {avg_fps:.2f} FPS, while the median "
    f"processing time was {median_time:.2f} ms. The average processing "
    f"time of {avg_time:.2f} ms is higher than the median because the "
    f"recorded maximum processing time reached {max_time:.2f} ms. "
    "This indicates that occasional slow frames affected the overall average."
)

add_paragraph(
    f"The YOLO class log recorded person detections in {person_frames} "
    f"frames. This describes the observed test session only and does not "
    "represent a general model accuracy measurement."
)

story.append(PageBreak())

# -------------------------------------------------
# Page 5: Graphs and Discussion
# -------------------------------------------------

add_heading("5. Graphical Performance Analysis")

if os.path.exists(FPS_GRAPH):
    add_subheading("Frame Rate (FPS)")
    story.append(Image(FPS_GRAPH, width=5.7 * inch, height=2.65 * inch))
    add_paragraph(
        "The FPS graph visualizes the frame-rate variation during the "
        "recorded session. Higher FPS values indicate faster frame processing."
    )
else:
    add_paragraph("FPS graph was not found in the project directory.")

if os.path.exists(TIME_GRAPH):
    add_subheading("Processing Time")
    story.append(Image(TIME_GRAPH, width=5.7 * inch, height=2.65 * inch))
    add_paragraph(
        "The processing-time graph shows the time required to process "
        "individual frames. Occasional spikes may result from model "
        "inference, system load, or initialization overhead."
    )
else:
    add_paragraph("Processing-time graph was not found in the project directory.")

story.append(PageBreak())

# -------------------------------------------------
# Page 6: Limitations and Conclusion
# -------------------------------------------------

add_heading("6. Limitations and Future Improvements")

add_subheading("Observed Limitations")
add_bullet(
    "The recorded FPS depends on the computer hardware, webcam resolution, "
    "model configuration, and background system load."
)
add_bullet(
    "The recorded test session is limited to the objects and conditions "
    "present during the evaluation."
)
add_bullet(
    "OpenCV contour classification may label irregular or noisy boundaries "
    "as Other."
)
add_bullet(
    "A single test session is not sufficient to establish general detection "
    "accuracy or robustness."
)
add_bullet(
    "The maximum processing-time spike indicates that performance can vary "
    "between frames."
)

add_subheading("Future Improvements")
add_bullet("Test the system under different lighting and background conditions.")
add_bullet("Evaluate more object categories and multiple test sessions.")
add_bullet("Tune model input resolution and confidence thresholds.")
add_bullet("Improve contour filtering and geometric shape classification.")
add_bullet("Measure precision, recall, and detection accuracy using labeled data.")
add_bullet("Evaluate performance on different hardware configurations.")

add_heading("7. Conclusion")
add_paragraph(
    "The project demonstrates an integrated computer vision pipeline "
    "combining YOLO object detection with OpenCV-based image processing "
    "and geometric contour analysis. It captures webcam frames, detects "
    "objects, analyzes contours, displays visual information, and records "
    "frame-level performance metrics."
)

add_paragraph(
    f"During the recorded {total_frames}-frame evaluation, the application "
    f"achieved an average of {avg_fps:.2f} FPS and an average processing "
    f"time of {avg_time:.2f} ms. The results provide a practical baseline "
    "for further optimization and testing."
)

add_paragraph(
    "The implementation fulfills the core demonstration goals of object "
    "detection, image preprocessing, contour extraction, shape classification, "
    "visual overlays, and performance logging. Further testing is recommended "
    "before making claims about general accuracy or real-world robustness."
)

# -------------------------------------------------
# Generate PDF
# -------------------------------------------------

doc.build(
    story,
    onFirstPage=add_page_number,
    onLaterPages=add_page_number
)

print("Whitepaper generated successfully!")
print("Output:", OUTPUT_PDF)
print("Frames analyzed:", total_frames)
print(f"Average FPS: {avg_fps:.2f}")
print(f"Average processing time: {avg_time:.2f} ms")
