"""Pixel based clothing colour for one person crop (no model, a few milliseconds).

The VLM is the slow part of the group pipeline and the small VLMs answer upper and lower colour
poorly. Colour does not need a language model, so this module reads it straight from the pixels of
the torso and leg regions of a person box. It returns names from the same vocabulary as
templates/description_schema.json.
"""
import cv2
import numpy as np

TORSO = (0.30, 0.54, 0.25, 0.75)   # y0, y1, x0, x1 as fractions of the person box
LEGS = (0.56, 0.88, 0.30, 0.70)
BUST = (0.62, 0.99, 0.2, 0.8)    # head and shoulders crop: the garment is the lower part


NEUTRAL_C = 3.0           # Lab chroma under which a colour counts as black, grey or white
NEUTRAL_C_SMALL = 9.0     # the same for crops under SMALL_PX wide, whose colours are noisy
SMALL_PX = 50


def name_lab(L, a, b):
    """Map one CIE Lab colour (L 0..100, a and b signed) to a schema colour name."""
    import math
    chroma = math.hypot(a, b)
    hue = math.degrees(math.atan2(b, a)) % 360
    if L < 18 or (L < 30 and chroma < 2.2 * NEUTRAL_C):
        return "black"
    if chroma < NEUTRAL_C or (chroma < 2 * NEUTRAL_C and L > 80):
        if L > 72:
            return "white"
        return "grey" if L > 32 else "black"
    if hue < 18 or hue >= 345:                      # red to pink
        return "pink" if L > 68 else ("brown" if (L < 36 and chroma < 30) else "red")
    if hue < 40:
        return "pink" if L > 72 else ("brown" if L < 42 else "red")
    if hue < 78:                                     # orange
        if L < 52:
            return "brown"
        return "orange" if chroma > 40 else ("white" if L > 78 else "brown")
    if hue < 105:                                    # yellow and olive
        if L > 72 and chroma > 40:
            return "yellow"
        return "green" if chroma > 18 and hue > 92 else "brown"
    if hue < 185:
        return "green"
    if hue < 262:                                    # cyan and teal
        return "green" if hue < 205 and chroma > 18 else "blue"
    if hue < 300:
        return "blue"
    if hue < 345:
        return "purple" if L < 62 else "pink"
    return "red"


def name_colour(h, s, v):
    """Map one HSV colour (h 0..179, s and v 0..255) to a schema colour name."""
    if v < 55:
        return "black"
    if s < 38:
        if v > 185:
            return "white"
        return "grey" if v > 95 else "black"
    deg = h * 2.0
    if deg < 12 or deg >= 340:
        if v > 190 and s < 130:
            return "pink"
        return "red" if v > 110 else "brown"
    if deg < 42:
        if v < 150:
            return "brown"
        return "orange"
    if deg < 68:
        if v > 170 and s > 120:
            return "yellow"
        return "green" if deg >= 52 else "brown"
    if deg < 182:
        return "green"
    if deg < 262:
        return "blue"
    if deg < 300:
        return "purple"
    return "pink" if v > 130 else "purple"


def name_cluster(hsv, lab, small=False):
    """HSV naming, except that a colour with almost no Lab chroma is neutral whatever its HSV saturation says."""
    L, a, b = lab[0] * 100 / 255, lab[1] - 128, lab[2] - 128
    if (a * a + b * b) ** .5 < (NEUTRAL_C_SMALL if small else NEUTRAL_C):
        return "black" if L < 30 else ("grey" if L < 72 else "white")
    return name_colour(*hsv)


def _normalise(crop):
    """Stretch brightness so dim camera footage and bright footage name colours the same way."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hi = float(np.percentile(hsv[..., 2], 97))
    if hi < 60:
        return crop
    gain = min(2.2, 225.0 / hi)
    if gain > 1.05:
        hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * gain, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return crop


def _region(img, box, frac):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ya, yb, xa, xb = frac
    return img[int(y0 + ya * h):int(y0 + yb * h), int(x0 + xa * w):int(x0 + xb * w)]


def _skin(hsv):
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return (h <= 22) & (s >= 40) & (s <= 175) & (v >= 70)


def _dominant(region, k=3, small_crop=False):
    """Return [(name, share, lab_centre)] clusters of one region, largest first."""
    if region.size == 0 or min(region.shape[:2]) < 3:
        return []
    small = cv2.resize(region, (24, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = ~_skin(hsv)
    if keep.mean() >= 0.3:        # skin of face, neck and arms is not clothing, unless nothing else is left
        hsv, lab = hsv[keep], lab[keep]
    k = min(k, len(lab))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, _ = cv2.kmeans(lab, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    out = []
    for i in range(k):
        m = labels == i
        if m.any():
            mean = np.median(hsv[m], axis=0)
            centre = np.median(lab[m], axis=0)
            out.append((name_cluster(np.median(hsv[m], axis=0), centre, small_crop), float(m.mean()), centre))
    return sorted(out, key=lambda c: -c[1])


def region_colour(region, small_crop=False, allow_multi=True):
    clusters = _dominant(region, small_crop=small_crop)
    if not clusters:
        return "unknown"
    names = {}
    for name, share, _ in clusters:
        names[name] = names.get(name, 0.0) + share
    ranked = sorted(names.items(), key=lambda kv: -kv[1])
    top, share = ranked[0]
    if allow_multi and len(ranked) > 1 and share < 0.62 and ranked[1][1] >= 0.33:
        a = next(c for c in clusters if c[0] == ranked[0][0])
        b = next(c for c in clusters if c[0] == ranked[1][0])
        if float(np.linalg.norm(a[2] - b[2])) >= 55:   # clearly different colours, not light and shade
            return "multicolour"
    return top


def _layout(w, h):
    """Which regions to read, from the box shape: a head and shoulders box has no visible legs."""
    ratio = h / max(w, 1)
    if ratio >= 1.75:
        return TORSO, LEGS
    if ratio >= 1.25:
        return (0.45, 0.85, 0.22, 0.78), None
    return BUST, None


def clothing_colours(frame_bgr, box):
    """Upper and lower colour of the person in `box` (x0, y0, x1, y1) of a BGR frame."""
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in box]
    box = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
    if box[2] - box[0] < 8 or box[3] - box[1] < 16:
        return {"upper_colour": "unknown", "lower_colour": "unknown"}
    crop = _normalise(frame_bgr[box[1]:box[3], box[0]:box[2]])
    ch, cw = crop.shape[:2]
    whole = (0, 0, cw, ch)
    upper, lower = _layout(cw, ch)
    return {
        "upper_colour": region_colour(_region(crop, whole, upper), cw < SMALL_PX),
        "lower_colour": region_colour(_region(crop, whole, lower), cw < SMALL_PX, allow_multi=False) if lower else "not_visible",
    }
