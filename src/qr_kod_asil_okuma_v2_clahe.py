"""Pyzbar V2 with a whole-region CLAHE retry when V2 returns no readings."""

import cv2 as cv

from qr_pyzbar_region_retry import RegionRetryReader
from qr_video_common import run_reader


class CLAHEReader(RegionRetryReader):
    retry_method = "pyzbar_region_clahe"

    def __init__(self):
        super().__init__()
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def process_region(self, gray):
        return self.clahe.apply(gray)


if __name__ == "__main__":
    run_reader(CLAHEReader, __doc__)
