"""Fallback decoding of the supplied image region without a detected QR quad."""

import cv2 as cv
import numpy as np

from qr_kod_asil_okuma_v2 import PyzbarReader, valid_quad
from qr_video_common import Reading, detect_quads


class RegionDetector:
    """Fall back to single-QR detection on OpenCV's multi-QR clustering error."""

    def __init__(self, detector):
        self.detector = detector

    def detectMulti(self, gray):
        try:
            return self.detector.detectMulti(gray)
        except cv.error as exc:
            if exc.code != -215 or exc.func != "kmeans":
                raise
            return False, None

    def detect(self, gray):
        return self.detector.detect(gray)


def read_region(reader, gray, timer, method):
    """Scan a grayscale region directly with Pyzbar."""
    readings = []
    for symbol in timer.call(reader.decode, gray, symbols=reader.qr_only):
        hull = cv.convexHull(np.asarray(symbol.polygon, dtype=np.int32)) if symbol.polygon else None
        quad = valid_quad(hull, gray.shape) if hull is not None and len(hull) == 4 else None
        readings.append(Reading(symbol.data, quad, method))
    return readings


def read_enhanced_region(reader, gray, detector, timer, method):
    """Decode an enhanced image, using detected quads if a direct scan fails."""
    readings = read_region(reader, gray, timer, method)
    if readings:
        return readings

    for detected in detect_quads(detector, gray):
        quad = valid_quad(detected, gray.shape)
        if quad is not None:
            readings.extend(Reading(r.payload, r.quad, method) for r in reader.read_rectified(gray, quad, timer))
    return readings


class RegionRetryReader(PyzbarReader):
    """Run V2 first, then try one transform on the entire supplied region."""

    def __init__(self):
        super().__init__()
        self.detector = RegionDetector(self.detector)

    def read(self, frame, timer):
        readings = super().read(frame, timer)
        # V2 retains the grayscale image from this call for tracking.
        gray = self.previous_gray
        retry_allowed = self.should_retry(gray)
        if readings or not retry_allowed:
            return readings

        processed = self.process_region(gray)
        if processed is None:
            return []
        return read_region(self, processed, timer, self.retry_method)

    def should_retry(self, gray):
        return True
