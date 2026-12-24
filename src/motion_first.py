"""Look for people only when something moved.

The person detector is the largest steady cost of a quiet door. A small grey copy of each frame goes through a background model
(MOG2) first, which takes about a millisecond. The detector runs when enough pixels changed, while somebody is being tracked, during the first
frames, and once every two seconds in any case, because MOG2 learns people who stand still as background.
"""
import cv2
import numpy as np


class MotionFirst:
    def __init__(self, detector, tracking, fps=4.0, share=.005, warmup_s=5., recheck_s=2.):
        self.detector, self.tracking, self.share = detector, tracking, share
        self.warmup, self.recheck = round(warmup_s * fps), max(1, round(recheck_s * fps))
        self.background = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        self.kernel = np.ones((3, 3), np.uint8)
        self.frames = self.skipped = 0

    def changed(self, jpeg):
        small = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        mask = (self.background.apply(small) == 255).astype(np.uint8)  # 127 is a shadow
        return float(cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel).mean()) >= self.share

    def __call__(self, jpeg):
        self.frames += 1
        changed = self.changed(jpeg)
        if changed or self.tracking() or self.frames <= self.warmup or self.frames % self.recheck == 0:
            return self.detector(jpeg)
        self.skipped += 1
        return []
