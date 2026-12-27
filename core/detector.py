"""YOLO inference service with canonical model capability reporting."""
from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
import numpy as np
from core.classes import SUPPORTED, canonical_label
from core.config import DEFAULT_MODEL_PATH, DETECTION_CONFIDENCE, DETECTION_IOU
from core.schemas import Detection

@dataclass(slots=True)
class DetectionModelInfo:
    model_path: str
    classes_available: list[str]

class YoloDetector:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH,
                 conf_threshold: float = DETECTION_CONFIDENCE,
                 iou_threshold: float = DETECTION_IOU) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._model = None
        self._names: dict[int, str] = {}
        self._available_classes: set[str] = set()
        self._lock = Lock()

    _normalize_label = staticmethod(canonical_label)

    def available_classes(self) -> list[str]:
        self.load()
        return sorted(self._available_classes)

    def supports_any_class(self, labels: set[str]) -> bool:
        self.load()
        return bool(self._available_classes & {canonical_label(label) for label in labels})

    def load(self) -> DetectionModelInfo:
        with self._lock:
            if self._model is None:
                from ultralytics import YOLO
                model = YOLO(self.model_path)
                names = model.names
                self._names = dict(enumerate(names)) if isinstance(names, list) else dict(names)
                self._available_classes = {canonical_label(str(name)) for name in self._names.values()}
                self._model = model
            return DetectionModelInfo(self.model_path, sorted(self._available_classes))

    def detect(self, frame_bgr: np.ndarray, *, confidence=None, iou=None) -> list[Detection]:
        self.load()
        with self._lock:
            results = self._model.predict(frame_bgr, conf=self.conf_threshold if confidence is None else confidence,
                                          iou=self.iou_threshold if iou is None else iou, max_det=100, verbose=False)
            detections = []
            if not results or results[0].boxes is None:
                return detections
            for box in results[0].boxes:
                label = canonical_label(str(self._names.get(int(box.cls.item()), "")))
                if label in SUPPORTED:
                    bbox = tuple(int(v) for v in box.xyxy[0].tolist())
                    detections.append(Detection(label, float(box.conf.item()), bbox))
            return detections

class ConfiguredDetector:
    """Per-run thresholds around a shared, thread-safe model instance."""
    def __init__(self, model: YoloDetector, confidence: float, iou: float):
        self.model = model
        self.confidence = confidence
        self.iou = iou

    def available_classes(self):
        return self.model.available_classes()

    def supports_any_class(self, labels):
        return self.model.supports_any_class(labels)

    def detect(self, frame):
        return self.model.detect(frame, confidence=self.confidence, iou=self.iou)
