import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

print("Loading YOLO...", flush=True)
model = YOLO("/home/ubuntu/models/yolov8n.pt")
print("YOLO loaded.", flush=True)

print("Creating RealSense pipeline...", flush=True)
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)

print("Starting RealSense...", flush=True)
pipeline.start(config)
print("RealSense started.", flush=True)

for frame_id in range(10):
    print(f"Reading frame {frame_id}...", flush=True)
    frames = pipeline.wait_for_frames(5000)

    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()

    img = np.asanyarray(color_frame.get_data())

    t0 = time.time()
    results = model(img, verbose=False)
    latency_ms = (time.time() - t0) * 1000

    found = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls != 0:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            z = depth_frame.get_distance(cx, cy)

            print(f"PERSON: conf={conf:.2f}, x={cx}, y={cy}, z={z:.2f}m, latency={latency_ms:.1f}ms", flush=True)

            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(img, f"Person Z={z:.2f}m", (x1, max(30,y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            found = True
            break
        if found:
            break

    if not found:
        print(f"No person, latency={latency_ms:.1f}ms", flush=True)

    if frame_id == 5:
        cv2.imwrite("person_3d_result.jpg", img)
        print("Saved person_3d_result.jpg", flush=True)

print("Done capturing.", flush=True)
os._exit(0)
