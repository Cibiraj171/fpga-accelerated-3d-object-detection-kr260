import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

model = YOLO("/home/ubuntu/models/yolov8n.pt")

# ---- COLOR CAPTURE ----
print("Capturing color...", flush=True)
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
pipe.start(cfg)

frames = pipe.wait_for_frames(10000)
color = frames.get_color_frame()
img = np.asanyarray(color.get_data())
cv2.imwrite("current_color.jpg", img)
os._exit(0)
