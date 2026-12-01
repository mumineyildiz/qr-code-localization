"""Pyzbar V2 with a whole-region adaptive threshold retry on failed reads."""

import cv2 as cv

from qr_pyzbar_region_retry import RegionRetryReader
from qr_video_common import run_reader


class ROIThresholdReader(RegionRetryReader):
    retry_method = "pyzbar_region_adaptive"

    def process_region(self, gray):
        return cv.adaptiveThreshold(
            gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 31, 5
        )


if __name__ == "__main__":
    run_reader(ROIThresholdReader, __doc__)
