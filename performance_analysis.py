import os
import pandas as pd
import matplotlib.pyplot as plt

project_folder = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(project_folder, "yolo_performance_results.csv")

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Performance CSV not found: {csv_path}")

data = pd.read_csv(csv_path)

required_columns = ["Frame", "Processing_Time_ms", "FPS"]
missing = [column for column in required_columns if column not in data.columns]

if missing:
    raise ValueError(f"Missing required CSV columns: {missing}")

data = data.dropna(subset=required_columns)
data = data[data["Processing_Time_ms"] > 0]

if data.empty:
    raise ValueError("No valid performance records found in the CSV.")

total_frames = len(data)
average_processing = data["Processing_Time_ms"].mean()
average_fps = data["FPS"].mean()
minimum_fps = data["FPS"].min()
maximum_fps = data["FPS"].max()

print("\n----- WEBCAM PERFORMANCE ANALYSIS -----")
print(f"CSV file: {csv_path}")
print(f"Valid frames: {total_frames}")
print(f"Average processing time: {average_processing:.3f} ms")
print(f"Average FPS: {average_fps:.2f}")
print(f"Minimum FPS: {minimum_fps:.2f}")
print(f"Maximum FPS: {maximum_fps:.2f}")

# Graph 1: FPS per frame
plt.figure(figsize=(12, 6))
plt.plot(data["Frame"], data["FPS"])
plt.title("Webcam FPS vs Frame Number")
plt.xlabel("Frame Number")
plt.ylabel("FPS")
plt.grid(True)
plt.tight_layout()

fps_graph_path = os.path.join(project_folder, "fps_graph.png")
plt.savefig(fps_graph_path, dpi=300)
plt.close()

# Graph 2: Processing time per frame
plt.figure(figsize=(12, 6))
plt.plot(data["Frame"], data["Processing_Time_ms"])
plt.title("Webcam Processing Time vs Frame Number")
plt.xlabel("Frame Number")
plt.ylabel("Processing Time (ms)")
plt.grid(True)
plt.tight_layout()

processing_graph_path = os.path.join(
    project_folder, "processing_time_graph.png"
)
plt.savefig(processing_graph_path, dpi=300)
plt.close()

print("\nGraphs saved:")
print(f"FPS graph: {fps_graph_path}")
print(f"Processing-time graph: {processing_graph_path}")    