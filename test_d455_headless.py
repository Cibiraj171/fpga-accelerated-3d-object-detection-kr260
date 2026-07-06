import pyrealsense2 as rs
import cv2
import numpy as np

print("Starting RealSense test...", flush=True)

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)

print("Starting pipeline...", flush=True)
pipeline.start(config)
print("Pipeline started.", flush=True)

try:
    for i in range(20):
        print(f"Waiting frame {i}...", flush=True)
        frames = pipeline.wait_for_frames(5000)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            print("Missing frame", flush=True)
            continue

        color_image = np.asanyarray(color_frame.get_data())
        distance = depth_frame.get_distance(320, 240)

        print(f"Frame {i}: Center distance = {distance:.2f} m", flush=True)

        if i == 5:
            cv2.imwrite("test.jpg", color_image)
            print("Saved test.jpg", flush=True)

finally:
    pipeline.stop()
    print("Finished", flush=True)
