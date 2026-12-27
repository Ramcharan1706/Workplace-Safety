"""Resource limits for anonymous public demo sessions; independent of Streamlit."""
from __future__ import annotations

MAX_IMAGES = 12
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_VIDEOS = 3
MAX_VIDEO_BYTES = 30 * 1024 * 1024
MAX_TOTAL_VIDEO_BYTES = 60 * 1024 * 1024
MAX_SECONDS = 90
MAX_FRAMES = 240
MAX_INCIDENT_DETAILS = 1000
MAX_PREVIEW_SIDE = 960
MAX_HISTORY = 8
MAX_PENDING = 3

def validate_uploads(items, kind: str) -> str | None:
    """Return a friendly error before reading any uploaded bytes."""
    if kind not in {"image", "video"}:
        raise ValueError("Unsupported input type")
    count, size, total = ((MAX_IMAGES,MAX_IMAGE_BYTES,MAX_IMAGES*MAX_IMAGE_BYTES)
                          if kind=="image" else (MAX_VIDEOS,MAX_VIDEO_BYTES,MAX_TOTAL_VIDEO_BYTES))
    if len(items)>count:
        return f"Choose at most {count} {'images' if kind=='image' else 'videos'}."
    sizes = [item.size for item in items]
    if any(n <= 0 for n in sizes):
        return "Remove empty files before starting."
    if any(n > size for n in sizes):
        return f"Each {kind} must be at most {size//(1024*1024)} MB."
    if sum(sizes)>total:
        return f"Combined uploads must be at most {total//(1024*1024)} MB."
    return None

def fit_frame(frame, max_side=MAX_PREVIEW_SIDE):
    import cv2
    h,w=frame.shape[:2]
    if max(h,w) <= max_side:
        return frame
    ratio=max_side/max(h,w)
    return cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)

def decode_image(raw):
    """Check image dimensions before decoding; apply EXIF orientation."""
    import io
    from PIL import Image, ImageOps
    import numpy as np
    if not raw or len(raw)>MAX_IMAGE_BYTES:
        raise ValueError("Image size exceeds limit")
    with Image.open(io.BytesIO(raw)) as img:
        if img.width*img.height>MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed limit")
        rgb=ImageOps.exif_transpose(img).convert("RGB")
        rgb.thumbnail((MAX_PREVIEW_SIDE,MAX_PREVIEW_SIDE))
        return np.asarray(rgb)[:,:,::-1].copy()
