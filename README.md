# RecySort AI

RecySort AI is a prototype that detects paper, cardboard, plastic and metal in images using a fine-tuned YOLO11n model. It includes a phone-friendly photo upload page served from a computer and a webcam preview.

## Project structure

```text
src/
  mobile_web.py                 Photo upload and detection web app
  detect.py                     Webcam detection
  collect_dataset.py            Capture and manually label photos
  export_custom_dataset.py      Split custom photos by capture session
  prepare_dataset.py            Convert selected TACO categories to YOLO
  annotate_distance.py          Manual distance-image annotation
  auto_annotate_distance.py     Assisted distance-image annotation
  build_recycle_big_fixed_v2.py  Build the provisional v2 dataset
models/
  best.pt                       Trained RecySort model
configs/
  data.example.yaml             Example local dataset layout
```

## Setup

Use Python 3.13, as used in the local prototype, or another version supported by your installed PyTorch build. Create a virtual environment and install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The original training environment used CUDA-enabled PyTorch. For GPU use, install a PyTorch and torchvision build compatible with your GPU and operating system before installing the requirements. CPU inference is supported.

## Run the photo app

```powershell
.\.venv\Scripts\python.exe src/mobile_web.py
```

Open `http://localhost:8502` on the computer. On a trusted local network, open `http://<computer-local-ip>:8502` on your phone. The app processes photos on the computer. Stop it with Ctrl+C. Phone camera behavior depends on the browser and device.

For a live webcam preview, run

```powershell
.\.venv\Scripts\python.exe src/detect.py
```

Both apps load `models/best.pt`.

## Results

The v2 baseline used 862 training images, 75 validation images and 75 test images. Training ran for 30 epochs at 640-pixel image size.

| Metric | Value |
| --- | --- |
| Best validation mAP50 | 88.1% |
| Validation mAP50–95 at that epoch | 64.7% |
| Validation precision at that epoch | 86.3% |
| Validation recall at that epoch | 85.4% |
| Test mAP50 | 73.5% |

The best validation mAP50–95 occurred at epoch 26. Results come from the saved v2 training CSV and test precision–recall plot. Real-world performance may differ, especially with new backgrounds, lighting and mixed materials.

## Dataset and training

Images, labels and training runs are kept out of this repository. Supply a dataset you have permission to use in YOLO detection format, with matching image and label filenames under the folders shown in `configs/data.example.yaml`. Adjust the config to match your local layout.

For original photos, run `src/collect_dataset.py` and follow the on-screen controls. Collect at least three separate sessions before running `src/export_custom_dataset.py`. The exporter keeps each session in one split.

With a prepared dataset and a local YOLO11n base checkpoint, an example training command is

```powershell
yolo detect train model=yolo11n.pt data=configs/data.example.yaml epochs=30 imgsz=640 batch=8
```

The dataset-building scripts may require external source files. In particular, `build_recycle_big_fixed_v2.py` uses a local ZIP and a machine-specific project path that must be adjusted for another computer. Review provisional labels before training.

## Credits and distribution

This project uses Ultralytics YOLO and PyTorch. The dataset preparation code also supports selected TACO categories. Check the applicable licenses and image permissions before redistributing datasets or trained weights. No dataset images are included here.
