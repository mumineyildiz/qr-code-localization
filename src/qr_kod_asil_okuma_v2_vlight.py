"""Use Zhou et al.'s VLight as the low-light retry after Pyzbar V2 and rotations."""

import cv2 as cv
import numpy as np

from qr_kod_asil_okuma_v2_dondurme import RotationReader
from qr_pyzbar_region_retry import RegionDetector, read_enhanced_region
from qr_video_common import run_reader


EXPOSURE_TARGET = 0.40
INPUT_LEVELS = np.linspace(0, 1, 256, dtype=np.float32)


def vlight_lut(power):
    """Build the 8-bit VLight table from equations 10–11 (10.1007/s11554-024-01532-7)."""
    offset = 1 / (5 * power + .05)
    inverse_gain = 1 - power**2
    phase = np.arctan2(-inverse_gain * (INPUT_LEVELS + offset), INPUT_LEVELS)
    return np.interp(phase, (phase[0], phase[-1]), (0, 255)).astype(np.uint8)


def vlight_enhance(frame):
    """Apply the article's adaptive curve to HSV value on one BGR frame."""
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    intensity = hsv[:, :, 2]
    mean = cv.mean(intensity)[0] / 255
    if mean == 0 or mean >= EXPOSURE_TARGET:
        return None
    power = 1 - mean / EXPOSURE_TARGET
    hsv[:, :, 2] = cv.LUT(intensity, vlight_lut(power))
    return cv.cvtColor(hsv, cv.COLOR_HSV2BGR)


class VLightReader(RotationReader):
    retry_method = "pyzbar_vlight"

    def __init__(self):
        super().__init__()
        self.enhancement_detector = RegionDetector(cv.QRCodeDetector())
        self.enhanced_frames = 0

    def retry_low_light(self, frame, timer):
        enhanced = vlight_enhance(frame)
        if enhanced is None:
            return []
        self.enhanced_frames += 1
        gray = cv.cvtColor(enhanced, cv.COLOR_BGR2GRAY)
        return read_enhanced_region(self, gray, self.enhancement_detector, timer, self.retry_method)


if __name__ == "__main__":
    run_reader(VLightReader, __doc__)
