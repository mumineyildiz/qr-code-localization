"""Pyzbar V2 with finder-sized block binarization on failed rectified reads."""

import cv2 as cv
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_pyzbar_region_retry import RegionDetector
from qr_video_common import Reading, run_reader


FINDER_RATIO = np.array([1, 1, 3, 1, 1])


def finder_runs(line):
    """Yield centers and middle-run widths for dark/light finder candidates."""
    edges = np.flatnonzero(np.diff(line, prepend=False, append=False))
    if len(edges) < 6:
        return
    runs = sliding_window_view(np.diff(edges), 5)[::2]
    modules = runs[:, 2] / 3.0
    tolerance = np.maximum(modules * 0.5, 1)[:, None]
    close = (np.abs(runs - modules[:, None] * FINDER_RATIO) <= tolerance).all(axis=1)
    for index in np.flatnonzero(close & (modules >= 1.5)):
        start = edges[index * 2 + 2]
        middle = int(runs[index, 2])
        yield start + middle // 2, middle


def finder_window(mask):
    """Confirm the finder ratio along both axes in each rectified corner."""
    extent = min(mask.shape) // 3
    sizes = []
    for rotation in range(4):
        corner = np.rot90(mask, rotation)[:extent, :extent]
        matches = []
        for y in range(0, extent, 3):
            for x, width in finder_runs(corner[y]):
                for center_y, height in finder_runs(corner[:, x]):
                    if abs(y - center_y) <= height / 3 and abs(width - height) <= max(width, height) / 4:
                        matches.append((width + height) / 2)
                        break
        if len(matches) >= 2:
            sizes.append(np.median(matches))
    return int(round(np.median(sizes))) if sizes else None


def iterative_threshold(block):
    """Intermeans threshold used for the first block in Chen et al."""
    threshold = float(block.mean())
    while True:
        low = block < threshold
        if not low.any() or low.all():
            break
        updated = (block[low].mean() + block[~low].mean()) / 2
        if updated == threshold:
            break
        threshold = updated
    return np.where(block < threshold, 255, 0).astype(np.uint8) if block.min() != block.max() else np.full_like(block, 255)


def chen_binarize(patch):
    """Adapt Chen et al. (2019), sections 3.1–3.3, to a rectified V2 patch."""
    kernel_size = max(3, round(max(patch.shape) / 7) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))
    contrast = cv.morphologyEx(patch, cv.MORPH_BLACKHAT, kernel)
    values = contrast.astype(np.float32)
    # The paper gives the local statistic coefficients but leaves this window unspecified.
    mean = cv.blur(values, (31, 31))
    variance = cv.blur(values * values, (31, 31)) - mean * mean
    sigma = np.sqrt(np.maximum(variance, 0))
    window = finder_window((values > 3 * sigma) & (values > mean))
    if window is None:
        # The local-statistics mask can suppress the dark finder runs at strong edges.
        _, mask = cv.threshold(contrast, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
        window = finder_window(mask != 0)
    if window is None:
        return None

    binary = np.empty_like(contrast)
    for top in range(0, contrast.shape[0], window):
        for left in range(0, contrast.shape[1], window):
            block = contrast[top:top + window, left:left + window]
            if top == left == 0:
                result = iterative_threshold(block)
            else:
                _, result = cv.threshold(block, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
            binary[top:top + window, left:left + window] = result
    return binary


class ChenReader(PyzbarReader):
    """Keep the V2 cascade and append a block-binarization retry per patch."""

    retry_method = "pyzbar_rectified_chen"

    def __init__(self):
        super().__init__()
        self.detector = RegionDetector(self.detector)
        self.failed_patches = 0
        self.block_decodes = 0

    def read_rectified(self, gray, quad, timer):
        readings = super().read_rectified(gray, quad, timer)
        if readings:
            return readings

        self.failed_patches += 1
        if cv.contourArea(quad, oriented=True) < 0:
            quad = np.ascontiguousarray(quad[::-1])
        edge = self.patch_size - 1
        target = np.array([[0, 0], [edge, 0], [edge, edge], [0, edge]], dtype=np.float32)
        transform = cv.getPerspectiveTransform(quad, target)
        patch = cv.warpPerspective(gray, transform, (self.patch_size, self.patch_size))
        binary = chen_binarize(patch)
        if binary is None:
            return readings

        self.block_decodes += 1
        symbols = timer.call(self.decode, self.with_white_border(binary), symbols=self.qr_only)
        return [Reading(symbol.data, quad, self.retry_method) for symbol in symbols]


if __name__ == "__main__":
    run_reader(ChenReader, __doc__)
