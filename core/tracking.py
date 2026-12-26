"""Session-local, per-camera association tracker (not biometric identification)."""
from dataclasses import dataclass
from core.association import _iou
from core.schemas import Detection

@dataclass
class Track:
    box: tuple[int,int,int,int]
    last_frame: int

class PersonTracker:
    def __init__(self, max_age: int = 12, min_iou: float = .25):
        self.max_age = max_age
        self.min_iou = min_iou
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, persons: list[Detection], frame_index: int) -> list[int]:
        self.tracks = {i:t for i,t in self.tracks.items() if frame_index-t.last_frame <= self.max_age}
        candidates = [(_iou(t.box,p.bbox),i,j) for i,t in self.tracks.items()
                      for j,p in enumerate(persons)]
        ids, used = {}, set()
        for overlap,i,j in sorted(candidates,reverse=True):
            if overlap < self.min_iou: break
            if i not in used and j not in ids:
                ids[j] = i
                used.add(i)
        for j,p in enumerate(persons):
            if j not in ids:
                ids[j] = self.next_id
                self.next_id += 1
            self.tracks[ids[j]] = Track(p.bbox,frame_index)
        return [ids[j] for j in range(len(persons))]
