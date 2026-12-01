"""Pyzbar QR reader with bounded optical flow and perspective correction."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from qr_video_common import Reading, detect_quads, run_reader


@dataclass
class Region:
    quad: np.ndarray
    age: int = 0


def valid_quad(points, image_shape):
    quad = np.ascontiguousarray(points, dtype=np.float32).reshape(4, 2)
    height, width = image_shape
    if (
        not np.isfinite(quad).all()
        or (quad < 0).any()
        or (quad >= [width, height]).any()
        or not cv.isContourConvex(quad)
        or cv.contourArea(quad) < 16
    ):
        return None
    return quad


def overlaps(first, second):
    first_min, first_max = first.min(axis=0), first.max(axis=0)
    second_min, second_max = second.min(axis=0), second.max(axis=0)
    intersection = np.maximum(0, np.minimum(first_max, second_max) - np.maximum(first_min, second_min))
    intersection_area = np.prod(intersection)
    union_area = np.prod(first_max - first_min) + np.prod(second_max - second_min) - intersection_area
    return union_area > 0 and intersection_area / union_area >= 0.5


class PyzbarReader:
    max_tracking_age = 5
    patch_size = 256

    def __init__(self):
        try:
            from pyzbar.pyzbar import ZBarSymbol, decode
        except ImportError as exc:
            raise SystemExit(f"Pyzbar and the native ZBar library are required: {exc}") from exc
        self.decode = decode
        self.qr_only = [ZBarSymbol.QRCODE]
        self.detector = cv.QRCodeDetector()
        self.previous_gray = None
        self.regions = []

    def read(self, frame, timer):
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        raw = timer.call(self.decode, gray, symbols=self.qr_only)
        readings = []
        regions = []
        for quad in detect_quads(self.detector, gray):
            quad = valid_quad(quad, gray.shape)
            if quad is not None:
                regions.append(Region(quad))

        for symbol in raw:
            hull = cv.convexHull(np.asarray(symbol.polygon, dtype=np.int32)) if symbol.polygon else None
            quad = valid_quad(hull, gray.shape) if hull is not None and len(hull) == 4 else None
            readings.append(Reading(symbol.data, quad, "pyzbar_raw"))
            if quad is not None and not any(overlaps(quad, region.quad) for region in regions):
                regions.append(Region(quad))

        if self.previous_gray is not None and self.previous_gray.shape == gray.shape:
            for previous in self.regions:
                if previous.age >= self.max_tracking_age:
                    continue
                quad = self.track(previous.quad, gray)
                if quad is not None and not any(overlaps(quad, region.quad) for region in regions):
                    regions.append(Region(quad, previous.age + 1))

        for region in regions:
            if any(reading.quad is not None and overlaps(reading.quad, region.quad) for reading in readings):
                continue
            readings.extend(self.read_rectified(gray, region.quad, timer))

        self.previous_gray = gray
        self.regions = regions
        return readings

    def track(self, quad, gray):
        old_points = quad.reshape(4, 1, 2)
        new_points, forward_status, _ = cv.calcOpticalFlowPyrLK(self.previous_gray, gray, old_points, None)
        if new_points is None or forward_status is None or not forward_status.all():
            return None
        tracked = valid_quad(new_points, gray.shape)
        if tracked is None:
            return None
        back_points, back_status, _ = cv.calcOpticalFlowPyrLK(gray, self.previous_gray, new_points, None)
        if back_points is None or back_status is None or not back_status.all():
            return None
        if not np.isfinite(back_points).all() or (np.linalg.norm(old_points - back_points, axis=2) > 1.5).any():
            return None
        area_ratio = cv.contourArea(tracked) / cv.contourArea(quad)
        return tracked if 0.5 <= area_ratio <= 2.0 else None

    def read_rectified(self, gray, quad, timer):
        if cv.contourArea(quad, oriented=True) < 0:
            quad = np.ascontiguousarray(quad[::-1])
        edge = self.patch_size - 1
        target = np.array([[0, 0], [edge, 0], [edge, edge], [0, edge]], dtype=np.float32)
        transform = cv.getPerspectiveTransform(quad, target)
        patch = cv.warpPerspective(gray, transform, (self.patch_size, self.patch_size))
        symbols = timer.call(self.decode, self.with_white_border(patch), symbols=self.qr_only)
        method = "pyzbar_rectified"
        if not symbols:
            binary = cv.adaptiveThreshold(patch, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 31, 5)
            symbols = timer.call(self.decode, self.with_white_border(binary), symbols=self.qr_only)
            method = "pyzbar_rectified_adaptive"
        return [Reading(symbol.data, quad, method) for symbol in symbols]

    def with_white_border(self, patch):
        border = self.patch_size // 6
        return cv.copyMakeBorder(patch, border, border, border, border, cv.BORDER_CONSTANT, value=255)


if __name__ == "__main__":
    run_reader(PyzbarReader, __doc__)
