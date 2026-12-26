# PPE model training & evaluation

The repository's generic COCO YOLO weights do not recognize helmets or safety vests.
The application reports unsupported PPE as Unknown. It does **not** infer equipment
from the names of image folders.

## Dataset

Gather authorized workplace images with bounding-box annotations and consistent
class names (`person`, `helmet`, `vest`, and machinery types like `forklift`).
Optionally annotate explicit `no_helmet` and `no_vest` regions.
A safe/unsafe image-level class is not a substitute for person/PPE boxes.

Create `images/{train,val,test}` and `labels/{train,val,test}`. Split by camera/site,
video, and worker sequence, not by individual frames from the same recording.
Each label: `class_id center_x center_y width height` in normalized coordinates.
Copy `dataset_template.yaml` into your dataset, then set its root path.

## Train and evaluate

```bash
python training/train_and_validate.py --data datasets/workplace_ppe/data.yaml --base yolov8n.pt --epochs 80 --device 0
# OR evaluate trusted, previously trained weights:
python training/train_and_validate.py --data datasets/workplace_ppe/data.yaml --eval-only models/ppe.pt --device cpu
```

The script evaluates independent test data and writes `results/model_validation.json`
with precision, recall, mAP50, mAP50-95, per-class AP, and inference timing.
The trained weights must be copied to `models/ppe.pt` or pointed to using
`WPS_YOLO_MODEL`. Choose and tune thresholds on validation data; do not tune on the test set.
Use independent test videos to measure person tracking identity switches and false
alerts per observation. Human-review misses and false alarms under occlusion,
lighting differences and crowded scenes.

No trained PPE weights or validated benchmark are claimed by this update.
