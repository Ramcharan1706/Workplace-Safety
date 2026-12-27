"""Thread-safe monitoring session used by local and browser video inputs."""
from collections import deque
from datetime import datetime,timezone
from pathlib import Path
from threading import RLock
import time
from uuid import uuid4
from analytics.aggregator import SafetyAnalytics
from core.pipeline import SafetyPipeline
from core.public_limits import MAX_FRAMES, MAX_INCIDENT_DETAILS, MAX_SECONDS

class MonitorRun:
    def __init__(self,pipeline: SafetyPipeline,source_mode: str,model_name: str,max_seconds: int=MAX_SECONDS, max_frames: int=MAX_FRAMES):
        self.pipeline = pipeline
        self.source_mode = source_mode
        self.model_name = Path(model_name).name
        self.session_id = str(uuid4())
        self.started_at = datetime.now(timezone.utc)
        self.started_monotonic = None
        self.max_seconds = min(max(1, int(max_seconds)), MAX_SECONDS)
        self.max_frames = min(max(1, int(max_frames)), MAX_FRAMES)
        self.stop_reason = None
        self.omitted_incident_details = 0
        self.ended_at = None
        self.interruption = None
        self.analytics = SafetyAnalytics()
        self.events = []
        self.rows = deque(maxlen=1200)
        self.frame_indexes = {}
        self.lock = RLock()

    def process(self,image,camera_id):
        with self.lock:
            if self.ended_at is not None:
                return None
            now=time.perf_counter()
            if self.started_monotonic is None:
                self.started_monotonic=now
                self.started_at=datetime.now(timezone.utc)
            elif now-self.started_monotonic >= self.max_seconds:
                self.stop_reason="Time limit reached"
                self.finish()
                return None
            if self.analytics.frames >= self.max_frames:
                self.stop_reason="Frame limit reached"
                self.finish()
                return None
            idx = self.frame_indexes.get(camera_id,0)+1
            self.frame_indexes[camera_id] = idx
            begin=time.perf_counter()
            result=self.pipeline.process_frame(image,camera_id,idx)
            result.fps=1/max(.000001,time.perf_counter()-begin)
            self.analytics.update(result)
            remaining=max(0,MAX_INCIDENT_DETAILS-len(self.events))
            self.events.extend(result.violations[:remaining])
            self.omitted_incident_details+=max(0,len(result.violations)-remaining)
            for a in result.assessments:
                self.rows.append(dict(timestamp=result.timestamp.isoformat(),camera_id=camera_id,
                    person_id=a.person_id,status=a.status,helmet=a.has_helmet,vest=a.has_vest,
                    near_machinery=a.near_machinery,machinery_distance_px=a.nearest_machinery_distance,
                    score=a.score,evidence_confidence=a.confidence_context,reason=a.reason))
            return result

    def snapshot(self):
        with self.lock:
            return self._summary()

    def _summary(self):
        summary=self.analytics.summary()
        summary["interruption"]=self.interruption
        summary["stop_reason"]=self.stop_reason
        summary["omitted_incident_details"]=self.omitted_incident_details
        if self.interruption and summary["session_verdict"]=="Observed compliant":
            summary["session_verdict"]="Inconclusive"
            summary["session_reason"]="Processing interrupted; available observations only"
        return summary

    def interrupt(self,reason):
        with self.lock:
            self.interruption=reason
            return self.finish()

    def finish(self):
        with self.lock:
            if self.ended_at is None: self.ended_at=datetime.now(timezone.utc)
            return dict(session_id=self.session_id, source_mode=self.source_mode, model_name=self.model_name,
                        started_at=self.started_at.isoformat(),ended_at=self.ended_at.isoformat(),summary=self._summary())

    def recent_rows(self):
        with self.lock:
            return list(self.rows)
