\# FPGA-Accelerated 3D Object Detection on AMD KR260 with Intel RealSense D455



This project implements a real-time embedded AI vision pipeline on the AMD Kria KR260 Robotics Starter Kit using an Intel RealSense D455 RGB-D camera.



YOLOv3 neural-network inference is executed on the KR260 FPGA-based DPU through PYNQ/Vitis AI. The ARM processing system handles camera acquisition, preprocessing, post-processing, depth lookup, visualization, and logging.



\## Pipeline



RealSense D455 RGB-D capture → Image preprocessing → KR260 FPGA DPU inference → Object detection → Depth extraction → Annotated output and CSV logging



\## Results



\- DPU inference latency: approximately 110 ms per frame

\- Live throughput: approximately 9.1 FPS

\- Person detection confidence: up to 1.00

\- Real-time depth estimation using Intel RealSense D455

\- Saved annotated frames and CSV detection logs



\## Hardware



\- AMD Kria KR260 Robotics Starter Kit

\- Intel RealSense D455 RGB-D camera

\- Windows laptop for SSH and file transfer



\## Main files



\- `realsense\_dpu\_yolov3\_live.py` — final live FPGA DPU + RealSense pipeline

\- `realsense\_dpu\_yolov3\_test.py` — single-frame validation

\- `dpu\_yolov3.py` — converted YOLOv3 DPU inference logic

\- `realtime\_person\_3d\_cpu.py` — CPU baseline

\- `dpu.bit`, `dpu.hwh`, `dpu.xclbin` — DPU overlay files

\- `tf\_yolov3\_voc.KR260.xmodel` — compiled YOLOv3 model for KR260 DPU

\- `results/` — annotated outputs, logs, and benchmark evidence



\## Run live pipeline



```bash

cd \~/projects/kr260\_d455\_tracking

source /etc/profile.d/pynq\_venv.sh

sudo -E env PATH="$PATH" PYTHONPATH="$PYTHONPATH" python3 realsense\_dpu\_yolov3\_live.py --frames 5 --save-every 1

