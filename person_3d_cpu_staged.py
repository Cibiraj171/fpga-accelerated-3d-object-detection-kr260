import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

COLOR_IMG = "color_test.jpg"
OUT_IMG = "person_3d_staged_result.jpg"

print("Loading YOLO...", flush=True)
model = YOLO("/home/ubuntu/models/yolov8n.pt")
print("YOLO loaded.", flush=True)

# 1. Capture color frame
print("Capturing color frame...", flush=True)
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
pipe.start(cfg)

frames = pipe.wait_for_frames(5000)
color = frames.get_color_frame()
img = np.asanyarray(color.get_data())
cv2.imwrite(COLOR_IMG, img)
print("Saved color frame.", flush=True)

# 2. YOLO detection
print("Running YOLO...", flush=True)
t0 = time.time()
results = model(COLOR_IMG, verbose=False)
latency_ms = (time.time() - t0) * 1000

person_box = None

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        if cls == 0:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_box = (x1, y1, x2, y2, conf)
            break
    if person_box:
        break

if person_box is None:
    print(f"No person detected. YOLO latency={latency_ms:.1f} ms", flush=True)
    os._exit(0)

x1, y1, x2, y2, conf = person_box
cx = (x1 + x2) // 2
cy = (y1 + y2) // 2

print(f"Person bbox: x1={x1}, y1={y1}, x2={x2}, y2={y2}, cx={cx}, cy={cy}, conf={conf:.2f}", flush=True)

# 3. Capture depth-only frame
print("Capturing depth frame...", flush=True)
dpipe = rs.pipeline()
dcfg = rs.config()
dcfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
dpipe.start(dcfg)

dframes = dpipe.wait_for_frames(5000)
depth = dframes.get_depth_frame()

z = depth.get_distance(cx, cy)

print(f"PERSON_3D: x={cx}, y={cy}, z={z:.2f} m, conf={conf:.2f}, YOLO latency={latency_ms:.1f} ms", flush=True)

# 4. Draw result
cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
cv2.putText(img, f"Person Z={z:.2f}m", (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv2.imwrite(OUT_IMG, img)
print(f"Saved {OUT_IMG}", flush=True)

os._exit(0)
