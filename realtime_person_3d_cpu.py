import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

model = YOLO("/home/ubuntu/models/yolov8n.pt")

OUT_DIR = "results/realtime_cpu"
os.makedirs(OUT_DIR, exist_ok=True)

for run_id in range(5):
    print(f"\n=== Frame {run_id} ===", flush=True)

    # Capture RGB
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
    pipe.start(cfg)
    frames = pipe.wait_for_frames(5000)
    color = frames.get_color_frame()
    img = np.asanyarray(color.get_data())

    # YOLO
    t0 = time.time()
    results = model(img, verbose=False)
    latency_ms = (time.time() - t0) * 1000

    person = None
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                person = (x1, y1, x2, y2, conf)
                break
        if person:
            break

    if person is None:
        print(f"No person detected | latency={latency_ms:.1f} ms", flush=True)
        cv2.imwrite(f"{OUT_DIR}/frame_{run_id}_noperson.jpg", img)
        continue

    x1, y1, x2, y2, conf = person
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    # Capture depth separately
    dpipe = rs.pipeline()
    dcfg = rs.config()
    dcfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
    dpipe.start(dcfg)
    dframes = dpipe.wait_for_frames(5000)
    depth = dframes.get_depth_frame()
    z = depth.get_distance(cx, cy)

    print(f"PERSON: conf={conf:.2f}, x={cx}, y={cy}, z={z:.2f} m, latency={latency_ms:.1f} ms", flush=True)

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
    cv2.putText(img, f"Person {conf:.2f} Z={z:.2f}m", (x1, max(30, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(img, f"CPU latency={latency_ms:.1f}ms", (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imwrite(f"{OUT_DIR}/frame_{run_id}_person.jpg", img)

print("\nSaved results in results/realtime_cpu", flush=True)
os._exit(0)
