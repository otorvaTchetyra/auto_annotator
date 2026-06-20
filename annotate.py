import argparse
import os
import shutil
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = "yolo11x.pt"

def annotate(input_dir: str, conf: float = 0.25, save_vis: bool = True):
    input_dir = Path(input_dir)
    labels_dir = input_dir / "labels"
    vis_dir = input_dir / "visualized"
    labels_dir.mkdir(exist_ok=True)
    if save_vis:
        vis_dir.mkdir(exist_ok=True)

    model = YOLO(MODEL_PATH)

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in extensions]

    if not images:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(images)} images. Running YOLOv11x...")

    total_boxes = 0
    for img_path in images:
        results = model(str(img_path), conf=conf, verbose=False)
        result = results[0]

        label_path = labels_dir / (img_path.stem + ".txt")
        h, w = result.orig_shape

        lines = []
        for box in result.boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        with open(label_path, "w") as f:
            f.write("\n".join(lines))

        total_boxes += len(lines)
        print(f"  {img_path.name}: {len(lines)} objects detected")

        if save_vis:
            vis_path = vis_dir / img_path.name
            result.save(filename=str(vis_path))

    classes = model.names
    classes_path = input_dir / "classes.txt"
    with open(classes_path, "w") as f:
        for i in range(len(classes)):
            f.write(classes[i] + "\n")

    print(f"\nDone!")
    print(f"  Total boxes: {total_boxes}")
    print(f"  Labels saved: {labels_dir}")
    if save_vis:
        print(f"  Visualizations saved: {vis_dir}")
    print(f"  Classes file: {classes_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv11 Auto-Annotator")
    parser.add_argument("input", help="Path to folder with images")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--no-vis", action="store_true", help="Skip saving visualized images")
    args = parser.parse_args()

    annotate(args.input, conf=args.conf, save_vis=not args.no_vis)
