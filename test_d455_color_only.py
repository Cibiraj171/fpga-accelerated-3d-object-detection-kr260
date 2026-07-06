import os
import pyrealsense2 as rs
import cv2
import numpy as np

print("Starting color-only test...", flush=True)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)

print("Starting pipeline...", flush=True)
pipeline.start(config)
print("Pipeline started.", flush=True)

for i in range(10):
    frames = pipeline.wait_for_frames(5000)
    color = frames.get_color_frame()
    img = np.asanyarray(color.get_data())

    print(f"Frame {i}: color shape = {img.shape}", flush=True)

    if i == 5:
        cv2.imwrite("color_test.jpg", img)
        print("Saved color_test.jpg", flush=True)

print("Capture complete. Exiting now.", flush=True)
os._exit(0)
