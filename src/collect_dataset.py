"""Capture and manually label original recycling photos with a webcam."""
import cv2
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "custom_raw"
NAMES = ["paper", "cardboard", "plastic", "metal"]


def main():
    image_dir, label_dir = RAW / "images", RAW / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    session = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open webcam. Close other camera apps and try again.")

    window = "RecySort dataset collector"
    cv2.namedWindow(window)
    frozen = None
    boxes = []
    state = {"class": 0, "start": None, "end": None}
    count = 0

    def mouse(event, x, y, flags, param):
        if frozen is None:
            return
        h, w = frozen.shape[:2]
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (x, y)
            state["end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["start"]:
            state["end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["start"]:
            x0, y0 = state["start"]
            left, right = sorted((x0, x))
            top, bottom = sorted((y0, y))
            if right - left >= 4 and bottom - top >= 4:
                boxes.append((state["class"], left, top, right, bottom))
            state["start"] = state["end"] = None

    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            if frozen is None:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Webcam frame could not be read.")
            else:
                frame = frozen
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / w, 640 / h)
            dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
            view = cv2.resize(frame, (dw, dh))
            for cls, x1, y1, x2, y2 in boxes:
                cv2.rectangle(view, (x1, y1), (x2, y2), (0, 230, 100), 2)
                cv2.putText(view, NAMES[cls], (x1, max(15, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 100), 1)
            if state["start"] and state["end"]:
                cv2.rectangle(view, state["start"], state["end"], (0, 220, 255), 2)
            if frozen is None:
                guide = "SPACE capture | Q quit"
            else:
                guide = "1 paper  2 cardboard  3 plastic  4 metal | drag box | S save  Z undo  R retake"
            cv2.rectangle(view, (0, 0), (dw, 47), (35, 35, 35), -1)
            cv2.putText(view, guide, (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, (255, 255, 255), 1)
            cv2.putText(view, f"Class: {NAMES[state['class']]} | Boxes: {len(boxes)} | Saved: {count}",
                        (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
            cv2.imshow(window, view)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                break
            if key == 32 and frozen is None:
                frozen = frame.copy()
                boxes.clear()
            elif frozen is not None:
                if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    state["class"] = key - ord("1")
                elif key == ord("z") and boxes:
                    boxes.pop()
                elif key == ord("r"):
                    frozen = None
                    boxes.clear()
                    state["start"] = state["end"] = None
                elif key == ord("s") and boxes:
                    stem = f"{session}_{uuid4().hex[:10]}"
                    lines = []
                    for cls, x1, y1, x2, y2 in boxes:
                        vals = ((x1 + x2) / (2 * dw), (y1 + y2) / (2 * dh),
                                (x2 - x1) / dw, (y2 - y1) / dh)
                        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in vals))
                    if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), frozen):
                        raise RuntimeError("Could not save image.")
                    (label_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    count += 1
                    print(f"Saved {stem}")
                    frozen = None
                    boxes.clear()
                    state["start"] = state["end"] = None
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Saved {count} photos in {RAW}")


if __name__ == "__main__":
    main()
