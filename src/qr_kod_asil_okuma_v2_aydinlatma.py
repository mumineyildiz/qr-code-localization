"""Pyzbar V2 with automatic low-brightness detection and illumination normalization."""

import cv2 as cv

from qr_pyzbar_region_retry import RegionRetryReader
from qr_video_common import run_reader
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness


def normalize_illumination(gray):
    """Adapt the closing/division method from doi:10.3390/electronics12194134.

    Choose a window from region size so the retry can also run when finder
    patterns are missing. The paper estimates its window from finder patterns.
    """
    window = max(3, round(min(gray.shape) * 0.10) | 1)
    smoothed = cv.GaussianBlur(gray, (3, 3), 0)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (window, window))
    background = cv.morphologyEx(smoothed, cv.MORPH_CLOSE, kernel)
    normalized = cv.divide(gray, background.clip(min=1), scale=200)
    return cv.adaptiveThreshold(
        normalized, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, window, 5
    )


class IlluminationReader(RegionRetryReader):
    retry_method = "pyzbar_low_light_normalized"

    def __init__(self):
        super().__init__()
        self.frames_checked = 0
        self.low_brightness_frames = 0
        self.normalization_attempts = 0

    def should_retry(self, gray):
        low_brightness = is_low_brightness(*grayscale_brightness_metrics(gray))
        self.frames_checked += 1
        self.low_brightness_frames += low_brightness
        return low_brightness

    def process_region(self, gray):
        self.normalization_attempts += 1
        return normalize_illumination(gray)


def main():
    reader = None

    def create_reader():
        nonlocal reader
        reader = IlluminationReader()
        return reader

    run_reader(create_reader, __doc__)
    print(f"Low-brightness frames: {reader.low_brightness_frames}/{reader.frames_checked}")
    print(f"Illumination normalization attempts: {reader.normalization_attempts}")


if __name__ == "__main__":
    main()
