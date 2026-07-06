import os
import time
import cv2
import numpy as np
import pyrealsense2 as rs

# Import functions/variables from converted YOLOv3 DPU notebook script
import dpu_yolov3 as yolo

OUT_DIR = "results/realsense_dpu"
os.makedirs(OUT_DIR, exist_ok=True)

print("Starting RealSense...", flush=True)

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
pipe.start(cfg)

print("Camera started. Capturing frame...", flush=True)

frames = pipe.wait_for_frames(5000)
color_frame = frames.get_color_frame()
depth_frame = frames.get_depth_frame()

img = np.asanyarray(color_frame.get_data())
image_size = img.shape[:2]

# YOLOv3 DPU expects RGB-style preprocessing through notebook function
input_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
image_data = np.array(yolo.pre_process(input_image, (416, 416)), dtype=np.float32)

print("Running FPGA DPU YOLOv3...", flush=True)

t0 = time.time()
yolo.image[0, ...] = image_data.reshape(yolo.shapeIn[1:])
job_id = yolo.dpu.execute_async(yolo.input_data, yolo.output_data)
yolo.dpu.wait(job_id)
latency_ms = (time.time() - t0) * 1000

conv_out0 = np.reshape(yolo.output_data[0], yolo.shapeOut0)
conv_out1 = np.reshape(yolo.output_data[1], yolo.shapeOut1)
conv_out2 = np.reshape(yolo.output_data[2], yolo.shapeOut2)

boxes, scores, classes = yolo.evaluate(
    [conv_out0, conv_out1, conv_out2],
    image_size,
    yolo.class_names,
    yolo.anchors
)

print(f"DPU detections: {len(boxes)}", flush=True)
print(f"DPU latency: {latency_ms:.2f} ms", flush=True)

for i, box in enumerate(boxes):
    top, left, bottom, right = box
    top, left, bottom, right = map(int, [top, left, bottom, right])

    cls_id = int(classes[i])
    label = yolo.class_names[cls_id]
    score = float(scores[i])

    cx = int((left + right) / 2)
    cy = int((top + bottom) / 2)

    if 0 <= cx < 640 and 0 <= cy < 480:
        z = depth_frame.get_distance(cx, cy)
    else:
        z = 0.0

    print(f"{label}: conf={score:.2f}, x={cx}, y={cy}, z={z:.2f} m", flush=True)

    cv2.rectangle(img, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)
    cv2.putText(img, f"{label} {score:.2f} Z={z:.2f}m",
                (left, max(30, top - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.putText(img, f"KR260 FPGA DPU latency={latency_ms:.1f}ms",
            (20, 460),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

out_path = f"{OUT_DIR}/realsense_dpu_result.jpg"
cv2.imwrite(out_path, img)

pipe.stop()

print(f"Saved {out_path}", flush=True)
os._exit(0)
