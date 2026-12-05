"""Classify 8-bit scene and QR brightness with a 256-bin histogram."""

from functools import cached_property

import cv2 as cv
import numpy as np

from qr_video_isik_tahmini import DEFAULT_MEDIAN_LIMIT, DEFAULT_P90_LIMIT, SCENE_THUMBNAIL_EDGE


ROI_MAX_EDGE = 480


def resize_long_edge(image, limit):
    height, width = image.shape[:2]
    edge = max(height, width)
    if edge <= limit:
        return image
    scale = limit / edge
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv.resize(image, size, interpolation=cv.INTER_AREA)


def histogram_percentile(cumulative, rank):
    """Match NumPy's default linear interpolation between adjacent order statistics."""
    lower = int(rank)
    weight = rank - lower
    minimum = int(cumulative.searchsorted(lower + 1))
    if weight == 0:
        return float(minimum)
    maximum = int(cumulative.searchsorted(lower + 2))
    span = maximum - minimum
    if weight < 0.5:
        return minimum + span * weight
    return maximum - span * (1 - weight)


def is_dark_gray(gray):
    """Use the same 480 px limit and fixed brightness thresholds as the reference."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
        raise ValueError("Expected a nonempty uint8 grayscale image.")
    gray = resize_long_edge(gray, ROI_MAX_EDGE)
    counts = cv.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cumulative = counts.cumsum(dtype=np.int64)
    last = gray.size - 1
    return (histogram_percentile(cumulative, last * 0.5) <= DEFAULT_MEDIAN_LIMIT
            and histogram_percentile(cumulative, last * 0.9) <= DEFAULT_P90_LIMIT)


def is_dark_scene(image):
    """Resize the BGR scene before grayscale conversion, as in the reference."""
    sample = resize_long_edge(image, SCENE_THUMBNAIL_EDGE)
    return is_dark_gray(cv.cvtColor(sample, cv.COLOR_BGR2GRAY))


class DeferredLowLightGate:
    """Create one gate per frame and call allows_lime only after both reads fail."""

    def __init__(self, image):
        self.image = image

    @cached_property
    def scene_dark(self):
        return is_dark_scene(self.image)

    def allows_lime(self, gray):
        return self.scene_dark and is_dark_gray(gray)
