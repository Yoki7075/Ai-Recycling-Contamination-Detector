from pathlib import Path

import torch
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "best.pt"

if __name__ == "__main__":
    model = YOLO(str(WEIGHTS))
    model.predict(
        source=0,
        show=True,
        device=0 if torch.cuda.is_available() else "cpu",
        conf=0.5,
    )
