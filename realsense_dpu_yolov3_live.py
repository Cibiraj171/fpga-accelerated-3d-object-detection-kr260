#!/usr/bin/env python3
import os
import time
import argparse
import signal

import cv2
import numpy as np
import pyrealsense2 as rs

import dpu_yolov3 as yolo


RUNNING = True


def stop_handler(sig, frame):
    global RUNNING
    RUNNING = False


signal.signal(signal.SIGINT, stop_handler)
signal.signal(signal.SIGTERM, stop_handler)


def run_dpu(img_bgr, depth_frame):
    image_size = img_bgr.shape[:2]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    image_data = np.array(yolo.pre_process(img_rgb, (416, 416)), dtype=np.float32)

    t0 = time.time()

    yolo.image[0, ...] = image_data.reshape(yolo.shapeIn[1:])
    job_id = yolo.dpu.execute_async(yolo.input_data, yolo.output_data)
    yolo.dpu.wait(job_id)

    latency_ms = (time.time() - t0) * 1000.0

    conv_out0 = np.reshape(yolo.output_data[0], yolo.shapeOut0)
    conv_out1 = np.reshape(yolo.output_data[1], yolo.shapeOut1)
    conv_out2 = np.reshape(yolo.output_data[2], yolo.shapeOut2)

    boxes, scores, classes = yolo.evaluate(
        [conv_out0, conv_out1, conv_out2],
        image_size,
        yolo.class_names,
        yolo.anchors,
    )

    detections = []
    annotated = img_bgr.copy()

    for i, box in enumerate(boxes):
        top, left, bottom, right = box
        top, left, bottom, right = map(int, [top, left, bottom, right])

        top = max(0, min(479, top))
        bottom = max(0, min(479, bottom))
        left = max(0, min(639, left))
        right = max(0, min(639, right))

        cls_id = int(classes[i])
        label = yolo.class_names[cls_id]
        conf = float(scores[i])

        cx = int((left + right) / 2)
        cy = int((top + bottom) / 2)

        z = 0.0
        if 0 <= cx < 640 and 0 <= cy < 480:
            z = float(depth_frame.get_distance(cx, cy))

        detections.append({
            "label": label,
            "confidence": conf,
            "cx": cx,
            "cy": cy,
            "z": z,
        })

        cv2.rectangle(annotated, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            annotated,
            f"{label} {conf:.2f} Z={z:.2f}m",
            (left, max(30, top - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    return annotated, detections, latency_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=30, help="Number of frames to process. Use 0 for infinite.")
    parser.add_argument("--display", action="store_true", help="Show OpenCV window. Use only with monitor/desktop.")
    parser.add_argument("--save-every", type=int, default=10, help="Save every N frames. Use 0 to disable.")
    parser.add_argument("--out-dir", default="results/realsense_dpu_live")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "live_log.csv")

    print("Starting RealSense D455...", flush=True)

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)

    profile = pipe.start(cfg)

    print("Camera started.", flush=True)
    print("Running KR260 FPGA DPU YOLOv3 live demo...", flush=True)

    frame_id = 0
    latencies = []
    start_all = time.time()

    try:
        with open(log_path, "w") as f:
            f.write("frame_id,dpu_latency_ms,num_detections,label,confidence,x,y,z_m\n")

            while RUNNING:
                if args.frames > 0 and frame_id >= args.frames:
                    break

                frames = pipe.wait_for_frames(5000)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()

                if not color_frame or not depth_frame:
                    print("Missing frame, skipping.", flush=True)
                    continue

                img = np.asanyarray(color_frame.get_data())

                annotated, detections, latency_ms = run_dpu(img, depth_frame)
                latencies.append(latency_ms)

                fps_inst = 1000.0 / latency_ms if latency_ms > 0 else 0.0

                cv2.putText(
                    annotated,
                    f"KR260 FPGA DPU: {latency_ms:.1f} ms | {fps_inst:.2f} FPS",
                    (15, 460),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                print(
                    f"Frame {frame_id}: detections={len(detections)}, latency={latency_ms:.2f} ms, fps={fps_inst:.2f}",
                    flush=True,
                )

                if detections:
                    for det in detections:
                        print(
                            f"  {det['label']}: conf={det['confidence']:.2f}, "
                            f"x={det['cx']}, y={det['cy']}, z={det['z']:.2f} m",
                            flush=True,
                        )
                        f.write(
                            f"{frame_id},{latency_ms:.2f},{len(detections)},"
                            f"{det['label']},{det['confidence']:.4f},"
                            f"{det['cx']},{det['cy']},{det['z']:.4f}\n"
                        )
                else:
                    f.write(f"{frame_id},{latency_ms:.2f},0,,,,,\n")

                if args.save_every > 0 and frame_id % args.save_every == 0:
                    out_img = os.path.join(args.out_dir, f"frame_{frame_id:04d}.jpg")
                    cv2.imwrite(out_img, annotated)

                if args.display:
                    cv2.imshow("KR260 DPU YOLOv3 RealSense", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("s"):
                        out_img = os.path.join(args.out_dir, f"manual_{frame_id:04d}.jpg")
                        cv2.imwrite(out_img, annotated)
                        print(f"Saved {out_img}", flush=True)

                frame_id += 1

    finally:
        pipe.stop()
        if args.display:
            cv2.destroyAllWindows()

        total_time = time.time() - start_all
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
        avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

        summary_path = os.path.join(args.out_dir, "summary.txt")
        with open(summary_path, "w") as f:
            f.write(f"Frames processed: {len(latencies)}\n")
            f.write(f"Average DPU latency ms: {avg_latency:.2f}\n")
            f.write(f"Average DPU FPS: {avg_fps:.2f}\n")
            f.write(f"Total elapsed s: {total_time:.2f}\n")

        print("Finished cleanly.", flush=True)
        print(f"Results saved in: {args.out_dir}", flush=True)
        print(f"Average DPU latency: {avg_latency:.2f} ms", flush=True)
        print(f"Average DPU FPS: {avg_fps:.2f}", flush=True)


if __name__ == "__main__":
    main()
