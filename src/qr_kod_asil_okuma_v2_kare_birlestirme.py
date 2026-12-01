"""Pyzbar V2 with causal, low-brightness multi-frame fusion for a single QR region."""

from collections import deque

import cv2 as cv
import numpy as np

from qr_pyzbar_region_retry import RegionRetryReader
from qr_video_common import run_reader
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness


def fuse_regions(current, history):
    """Align up to four previous grayscale regions, then average valid pixels.

    Inspired by the align-and-merge strategy of Liba et al. (2019). This
    adaptation works with decoded video frames and uses OpenCV ECC alignment.
    """
    height, width = current.shape
    if min(height, width) < 16:
        return None
    scale = min(1.0, 192 / max(height, width))
    sample_size = (max(8, round(width * scale)), max(8, round(height * scale)))

    def downsample(gray):
        return cv.resize(gray, sample_size, interpolation=cv.INTER_AREA)

    reference = downsample(current)
    if reference.std() < 1.0:
        return None

    total = current.astype(np.float32)
    weights = np.ones_like(total)
    source_mask = np.ones_like(current)
    sx, sy = sample_size[0] / width, sample_size[1] / height
    accepted = 0
    for previous in history:
        if previous.shape != current.shape:
            continue
        small = downsample(previous)
        if small.std() < 1.0:
            continue
        matrix = np.eye(2, 3, dtype=np.float32)
        try:
            score, matrix = cv.findTransformECC(
                reference, small, matrix, cv.MOTION_EUCLIDEAN,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, 1e-4),
            )
        except cv.error as exc:
            if exc.code != cv.Error.StsNoConv:
                raise
            continue
        if (
            not np.isfinite(matrix).all()
            or not np.isfinite(score) or score < 0.85
            or abs(matrix[0, 2]) > sample_size[0] * 0.15
            or abs(matrix[1, 2]) > sample_size[1] * 0.15
            or abs(matrix[1, 0]) > 0.21
        ):
            continue

        # Convert the warp from registration pixels to full-resolution ROI pixels.
        matrix[0, 1] *= sy / sx
        matrix[1, 0] *= sx / sy
        matrix[0, 2] /= sx
        matrix[1, 2] /= sy
        mask = cv.warpAffine(source_mask, matrix, (width, height),
                             flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP)
        if np.mean(mask) < 0.70:
            continue
        aligned = cv.warpAffine(previous, matrix, (width, height),
                                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                                borderMode=cv.BORDER_REPLICATE)
        total += aligned * mask
        weights += mask
        accepted += 1
        if accepted == 2:
            return np.rint(total / weights).astype(np.uint8)
    return None


class FrameFusionReader(RegionRetryReader):
    retry_method = "pyzbar_low_light_frame_fusion"

    def __init__(self):
        super().__init__()
        self.history = deque(maxlen=4)
        self.previous_candidates = ()
        self.frames_checked = 0
        self.low_brightness_frames = 0
        self.fusion_attempts = 0
        self.fused_frames = 0

    def should_retry(self, gray):
        if self.history and self.history[-1].shape != gray.shape:
            self.history.clear()
        self.previous_candidates = tuple(reversed(self.history))
        self.history.append(gray)
        dark = is_low_brightness(*grayscale_brightness_metrics(gray))
        self.frames_checked += 1
        self.low_brightness_frames += dark
        return dark and len(self.previous_candidates) >= 2

    def process_region(self, gray):
        self.fusion_attempts += 1
        merged = fuse_regions(gray, self.previous_candidates)
        if merged is not None:
            self.fused_frames += 1
        return merged


def main():
    reader = None

    def create_reader():
        nonlocal reader
        reader = FrameFusionReader()
        return reader

    run_reader(create_reader, __doc__)
    print(f"Low-brightness frames: {reader.low_brightness_frames}/{reader.frames_checked}")
    print(f"Fusion attempts: {reader.fusion_attempts}")
    print(f"Merged frames submitted to Pyzbar: {reader.fused_frames}")


if __name__ == "__main__":
    main()
