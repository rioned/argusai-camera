import numpy as np

class MotionDetector:
  """Background-subtraction motion detector on a small greyscale copy of the frame.
  sensitivity 0-100: higher = smaller changes count as motion."""
  def __init__(self, sensitivity=50, width=160, warmup=5):
    self.width, self.warmup = width, warmup
    self.set_sensitivity(sensitivity)
    self.bg = None
    self.seen = 0
    self.last_score = 0.0

  def set_sensitivity(self, sensitivity):
    s = min(max(float(sensitivity), 0), 100) / 100
    self.pixel_thresh = 45 - 30 * s        # per-pixel grey level change
    self.area_thresh = 0.02 - 0.0185 * s   # fraction of pixels that must change (2% .. 0.15%)

  def _prep(self, frame):
    import cv2
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (self.width, max(1, int(h * self.width / w))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)

  def update(self, frame):
    """returns (motion: bool, score: fraction of changed pixels)"""
    import cv2
    gray = self._prep(frame)
    if self.bg is None or self.bg.shape != gray.shape:
      self.bg, self.seen = gray, 0
      return False, 0.0
    diff = np.abs(gray - self.bg)
    score = float((diff > self.pixel_thresh).mean())
    # slow running average adapts to lighting changes but keeps moving objects in the foreground
    cv2.accumulateWeighted(gray, self.bg, 0.05)
    self.seen += 1
    self.last_score = score
    if self.seen < self.warmup: return False, score
    return score > self.area_thresh, score
