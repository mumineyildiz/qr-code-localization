"""Retry unread QR codes with Ali et al.'s multiscale exposure/contrast correction."""

import cv2 as cv
import numpy as np

from qr_kod_asil_okuma_v2_dondurme import RotationReader
from qr_pyzbar_region_retry import RegionDetector, read_enhanced_region
from qr_video_common import run_reader


PYRAMID_LEVELS = 3
MIN_GAIN_OFFSET = 0.15


def ali_value_enhance(value):
    """Apply the Laplacian-pyramid algorithm in equations 13–16 of Ali et al. (2020)."""
    current = value.astype(np.float32) / 255
    offset = max(MIN_GAIN_OFFSET, cv.mean(current)[0])
    contrast_bands = []
    for level in range(PYRAMID_LEVELS):
        reduced = cv.pyrDown(current)
        expanded = cv.pyrUp(reduced, dstsize=current.shape[::-1])
        illumination = np.minimum(1, expanded + offset)
        if level == PYRAMID_LEVELS - 1:
            reconstructed = current / illumination
        else:
            contrast_bands.append((current - expanded) / illumination)
        current = reduced

    for band in reversed(contrast_bands):
        reconstructed = cv.pyrUp(reconstructed, dstsize=band.shape[::-1]) + band
    return np.rint(np.clip(reconstructed, 0, 1) * 255).astype(np.uint8)


def ali_enhance(frame):
    """Correct the HSV value channel and reconstruct the BGR frame."""
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    hsv[:, :, 2] = ali_value_enhance(hsv[:, :, 2])
    return cv.cvtColor(hsv, cv.COLOR_HSV2BGR)


class AliReader(RotationReader):
    retry_method = "pyzbar_ali_multiscale"

    def __init__(self):
        super().__init__()
        self.enhancement_detector = RegionDetector(cv.QRCodeDetector())
        self.enhanced_frames = 0

    def retry_low_light(self, frame, timer):
        enhanced = ali_enhance(frame)
        self.enhanced_frames += 1
        gray = cv.cvtColor(enhanced, cv.COLOR_BGR2GRAY)
        return read_enhanced_region(self, gray, self.enhancement_detector, timer, self.retry_method)


if __name__ == "__main__":
    run_reader(AliReader, __doc__)
