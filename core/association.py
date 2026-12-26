"""Associate PPE with the correct body region and estimate image-space hazards."""
from __future__ import annotations
import math
from core.schemas import Detection

Box = tuple[int, int, int, int]

def _intersection(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

def _area(box: Box) -> int:
    return max(1, (box[2]-box[0])*(box[3]-box[1]))

def _iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    return inter / (_area(a) + _area(b) - inter)

def body_region(box: Box, kind: str) -> Box:
    x1,y1,x2,y2 = box
    h = y2-y1
    return (x1, y1, x2, y1 + max(1,int(.30*h))) if kind == "helmet" else (
        x1, y1+int(.15*h), x2, y1+max(1,int(.70*h)))

def region_visible(box: Box, kind: str, width: int, height: int) -> bool:
    # A cropped or tiny worker cannot be confidently inspected.
    x1,y1,x2,y2 = body_region(box, kind)
    return (box[3]-box[1] >= 64 and x2-x1 >= 16 and
            x1 > 1 and y1 > 1 and x2 < width-1 and y2 < height-1)

def assign_ppe(persons: list[Detection], items: list[Detection], kind: str) -> dict[int, Detection]:
    """One-to-one greedy assignment; an item cannot satisfy two workers."""
    matches = []
    for i, person in enumerate(persons):
        region = body_region(person.bbox, kind)
        for j,item in enumerate(items):
            contained = _intersection(region,item.bbox)/_area(item.bbox)
            if contained >= .45:
                matches.append((contained*item.confidence, i, j))
    assigned, used = {}, set()
    for _, i, j in sorted(matches, reverse=True):
        if i not in assigned and j not in used:
            assigned[i] = items[j]
            used.add(j)
    return assigned

def has_associated_item(person_box: Box, items: list[Detection]) -> bool:
    return any(_intersection(person_box,item.bbox)/_area(item.bbox) >= .45 for item in items)

def nearest_machinery_distance(person_box: Box, machinery: list[Detection]) -> float | None:
    """Minimum box-edge distance, zero for overlap; still only 2D image space."""
    ax1,ay1,ax2,ay2 = person_box
    distances = [math.hypot(max(ax1-m.bbox[2],m.bbox[0]-ax2,0),
                            max(ay1-m.bbox[3],m.bbox[1]-ay2,0)) for m in machinery]
    return min(distances, default=None)

def is_too_close_to_machinery(distance: float | None, threshold_px: float = 180) -> bool:
    return distance is not None and distance <= threshold_px
