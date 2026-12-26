"""Session-local detection, association, tracking and deduplicated incident orchestration."""
from __future__ import annotations
from datetime import datetime, timezone
import math
from core.association import assign_ppe, nearest_machinery_distance, region_visible
from core.classes import canonical_label
from core.decision import evaluate
from core.detector import YoloDetector
from core.scoring import compute_safety_score
from core.schemas import FrameResult, PersonAssessment, RiskLevel, ViolationEvent
from core.tracking import PersonTracker

class SafetyPipeline:
    def __init__(self, detector: YoloDetector, proximity_fraction: float = .05,
                 ppe_confidence: float = .60):
        if not 0 <= proximity_fraction <= 1 or not 0 <= ppe_confidence <= 1:
            raise ValueError("Thresholds must be between 0 and 1")
        self.detector = detector
        self.proximity_fraction = proximity_fraction
        self.ppe_confidence = ppe_confidence
        self.trackers: dict[str, PersonTracker] = {}
        self.active: dict[str, set[tuple[str,str]]] = {}

    def _ppe(self, i, kind, person, positive, negative, capabilities, width, height):
        pos, neg = positive.get(i), negative.get(i)
        if pos and neg:
            return None, None  # conflicting evidence
        if pos:
            return (True if pos.confidence >= self.ppe_confidence else None), pos.confidence
        if neg:
            return (False if neg.confidence >= self.ppe_confidence else None), neg.confidence
        if kind not in capabilities or not region_visible(person.bbox,kind,width,height):
            return None, None
        return False, None  # missing detection is a possible violation, not ground truth

    def process_frame(self, frame_bgr, camera_id: str, frame_index: int, fps: float = 0,
                      source_kind: str | None = None, dataset_label: str | None = None) -> FrameResult:
        # Ground truth labels are deliberately never used by inference.
        ts = datetime.now(timezone.utc)
        height,width = frame_bgr.shape[:2]
        detections = self.detector.detect(frame_bgr)
        capabilities = {canonical_label(c) for c in self.detector.available_classes()}
        persons = [d for d in detections if d.label == "person"]
        machinery = [d for d in detections if d.label == "machinery"]
        tracker = self.trackers.setdefault(camera_id, PersonTracker())
        ids = tracker.update(persons,frame_index)
        assignments = {kind: assign_ppe(persons,[d for d in detections if d.label == label],region)
                       for kind,label,region in (("helmet","helmet","helmet"),("vest","vest","vest"),
                           ("no_helmet","no_helmet","helmet"),("no_vest","no_vest","vest"))}
        assessments,events,current = [],[],set()
        previous = self.active.get(camera_id,set())
        # Keep incidents active through a short missed detection if the track survives.
        visible = {f"{camera_id}-p{tid}" for tid in ids}
        retained = {f"{camera_id}-p{tid}" for tid in tracker.tracks}
        current.update((pid,rule) for pid,rule in previous if pid in retained and pid not in visible)
        for i,(person,track_id) in enumerate(zip(persons,ids)):
            pid = f"{camera_id}-p{track_id}"
            helmet,hconf = self._ppe(i,"helmet",person,assignments["helmet"],assignments["no_helmet"],capabilities,width,height)
            vest,vconf = self._ppe(i,"vest",person,assignments["vest"],assignments["no_vest"],capabilities,width,height)
            distance = nearest_machinery_distance(person.bbox,machinery)
            near = (distance <= self.proximity_fraction*math.hypot(width,height)
                    if distance is not None else False if "machinery" in capabilities else None)
            decision = evaluate(helmet,vest,near)
            score = compute_safety_score(helmet,vest,None if near is None else not near,decision.risk_level)
            confidence = min([person.confidence]+[v for v in (hconf,vconf) if v is not None])
            assessment = PersonAssessment(pid,person.bbox,person.confidence,helmet,vest,distance,
                decision.rule_id,decision.reason,decision.status,score,decision.risk_level,confidence,
                near,hconf,vconf)
            assessments.append(assessment)
            # Log independent observed hazards, not repeated frames or only the most severe rule.
            risks = []
            for rule,value in (("R1_MACHINERY_PROXIMITY",near),("R2_NO_HELMET",helmet),("R3_NO_VEST",vest)):
                if value is None and (pid,rule) in previous:
                    current.add((pid,rule))
            if near is True: risks.append(evaluate(None,None,True))
            if helmet is False: risks.append(evaluate(False,None,None))
            if vest is False: risks.append(evaluate(None,False,None))
            for risk in risks:
                key = (pid,risk.rule_id)
                current.add(key)
                if key not in previous:
                    events.append(ViolationEvent(ts,camera_id,pid,risk.risk_level,risk.status,
                        risk.rule_id,risk.reason,score,confidence))
        self.active[camera_id] = current
        return FrameResult(camera_id,ts,frame_index,fps,detections,assessments,events)
