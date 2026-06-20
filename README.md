# YOLOv11x Auto-Annotator

> Built by **[Daniil Tchetyrkin](https://www.linkedin.com/in/daniil-tchetyrkin)** — automatic image annotation pipeline that replaces weeks of manual labeling with minutes of GPU inference.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLOv11](https://img.shields.io/badge/YOLOv11x-ultralytics-00FFFF)
![COCO](https://img.shields.io/badge/COCO-80_classes-orange)
![License](https://img.shields.io/badge/License-MIT-green)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Daniil_Tchetyrkin-0077B5?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/daniil-tchetyrkin)

---

## What it does

Takes a folder of raw images → outputs ready-to-use YOLO training data:

```
your_images/
├── photo1.jpg
├── photo2.jpg
├── labels/
│   ├── photo1.txt    ← YOLO format: class cx cy w h
│   └── photo2.txt
├── visualized/
│   ├── photo1.jpg    ← with bounding boxes drawn
│   └── photo2.jpg
└── classes.txt       ← 80 COCO class names
```

---

## Results Gallery

8 diverse scenes — birds, urban crowds, trams, city traffic, sport broadcast:

| Birds in snow | Urban crowd | Istanbul tram | NYC street |
|:---:|:---:|:---:|:---:|
| ![](test_images/visualized/52281681_605.jpg) | ![](test_images/visualized/images.jpeg) | ![](test_images/visualized/images2.jpeg) | ![](test_images/visualized/images3.jpeg) |

| Birds + cars | Lisbon tram | Park scene | Sport TV |
|:---:|:---:|:---:|:---:|
| ![](test_images/visualized/37470522_902.jpg) | ![](test_images/visualized/lisbon_lisboa_portugal_tram_old_town_historically_transport-901105.jpeg) | ![](test_images/visualized/none-251415978.webp) | ![](test_images/visualized/photo_5307991369659915783_w.jpg) |

---

## Quick Start

```bash
pip install ultralytics
python annotate.py test_images/
```

```
Found 8 images. Running YOLOv11x...
  52281681_605.jpg: 5 objects
  images.jpeg: 14 objects
  images2.jpeg: 11 objects
  images3.jpeg: 19 objects
  ...
Total boxes: 87
```

### Options

```bash
python annotate.py <folder> [--conf 0.25] [--no-vis]
```

| Argument | Default | Description |
|---|---|---|
| `folder` | required | Path to images folder |
| `--conf` | 0.25 | Confidence threshold |
| `--no-vis` | off | Skip saving visualized images |

**Confidence guide:**

| conf | Effect |
|---|---|
| 0.1 | Detect everything (more false positives) |
| 0.25 | Balanced (default) |
| 0.5 | Only confident detections |
| 0.7 | Very confident only |

---

## Model: YOLOv11x

| Model | Params | Speed | mAP |
|---|---|---|---|
| yolo11n | 2.6M | Fastest | lowest |
| yolo11s | 9.4M | Fast | |
| yolo11m | 20M | Medium | |
| yolo11l | 25M | Slow | |
| **yolo11x** | **57M** | **Slowest** | **Best** |

`yolo11x.pt` is downloaded automatically on first run.

---

## Annotation Format

Each `.txt` file follows the YOLO format — one object per line:

```
<class_id> <cx> <cy> <width> <height>
```

All coordinates are normalized to `[0, 1]` relative to image size. Compatible with:
- [Ultralytics YOLOv8/v11](https://docs.ultralytics.com)
- [Roboflow](https://roboflow.com)
- [Label Studio](https://labelstud.io)

---

## Jupyter Notebook

`auto_annotation_notebook.ipynb` — full walkthrough with:
- Pipeline explanation
- Code with comments
- Results gallery (2×4 grid)
- Annotation file inspection

Run on **Kaggle** (free GPU):

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/)

---

## Author

**Daniil Tchetyrkin** — ML enthusiast, building towards a career in computer vision and deep learning.

I designed and implemented this pipeline from scratch: model selection (YOLOv11x for max accuracy), coordinate normalization to YOLO format, batch inference loop, and visualization output — all tested on diverse real-world images.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-daniil--tchetyrkin-0077B5?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/daniil-tchetyrkin)
[![GitHub](https://img.shields.io/badge/GitHub-otorvaTchetyra-181717?logo=github&logoColor=white)](https://github.com/otorvaTchetyra)
