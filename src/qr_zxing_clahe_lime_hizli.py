"""Read supplied QR regions with ZXing-C++, CLAHE, and a lazy low-light LIME retry."""

from dataclasses import dataclass

import cv2 as cv

from qr_video_common import Reading
from qr_video_isik_tahmini_hizli import DeferredLowLightGate
from qr_zxing_low_light_retries import lime_gray


@dataclass
class RegionDecode:
    readings: list[Reading]
    stage: str
    lime_converged: bool | None = None


class ZxingClaheLimeReader:
    """Keep a reader per worker and one scene gate per source frame."""

    def __init__(self, decode, gate_factory=DeferredLowLightGate):
        self.decode = decode
        self.gate_factory = gate_factory
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def start_frame(self, image):
        return self.gate_factory(image)

    def read_roi(self, crop, gate):
        readings = self.decode(crop)
        if readings:
            return RegionDecode(readings, "ZXing")

        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        readings = self.decode(self.clahe.apply(gray))
        if readings:
            return RegionDecode(readings, "CLAHE")

        if not gate.allows_lime(gray):
            return RegionDecode([], "Boş")

        enhanced, converged = lime_gray(crop, gray)
        return RegionDecode(self.decode(enhanced), "LIME", converged)
