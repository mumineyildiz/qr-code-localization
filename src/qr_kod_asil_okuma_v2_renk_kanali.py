"""Retry low-brightness QR readings using individual visible RGB channels."""

import cv2 as cv
import numpy as np

from qr_kod_asil_okuma_v2 import PyzbarReader, valid_quad
from qr_pyzbar_region_retry import RegionDetector
from qr_video_common import Reading, run_reader
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness


class ColorChannelReader(PyzbarReader):
    """Compare local contrast in visible channels after a failed V2 read."""

    channels = (("red", 2), ("green", 1), ("blue", 0))

    def __init__(self):
        super().__init__()
        self.detector = RegionDetector(self.detector)
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def read(self, frame, timer):
        readings = super().read(frame, timer)
        gray = self.previous_gray
        if readings or not is_low_brightness(*grayscale_brightness_metrics(gray)):
            return readings

        for name, index in self.channels:
            visible = cv.extractChannel(frame, index)
            enhanced = self.clahe.apply(visible)
            symbols = timer.call(self.decode, enhanced, symbols=self.qr_only)
            for symbol in symbols:
                hull = cv.convexHull(np.asarray(symbol.polygon, dtype=np.int32)) if symbol.polygon else None
                quad = valid_quad(hull, gray.shape) if hull is not None and len(hull) == 4 else None
                readings.append(Reading(symbol.data, quad, f"pyzbar_visible_{name}_clahe"))
            if readings:
                break
        return readings


if __name__ == "__main__":
    run_reader(ColorChannelReader, __doc__)
