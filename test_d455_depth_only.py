import pyrealsense2 as rs

print("Starting depth-only test...", flush=True)

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)

print("Starting pipeline...", flush=True)
pipeline.start(config)
print("Pipeline started.", flush=True)

for i in range(10):
    frames = pipeline.wait_for_frames(5000)
    depth = frames.get_depth_frame()
    print(f"Frame {i}: distance = {depth.get_distance(320,240):.2f} m", flush=True)

pipeline.stop()
print("Finished", flush=True)
