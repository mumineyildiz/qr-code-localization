"""Retry failed QR reads at 180° and then 90° clockwise before low-light enhancement."""

from functools import partial

import cv2 as cv
import numpy as np

from qr_kod_asil_okuma_v2 import valid_quad
from qr_kod_asil_okuma_v2_adaptif_unet import AdaptiveUNetReader
from qr_video_common import Reading, run_reader


ROTATIONS = (
    (cv.ROTATE_180, "pyzbar_rotate_180"),
    (cv.ROTATE_90_CLOCKWISE, "pyzbar_rotate_90_cw"),
)


def original_quad(polygon, rotation, shape):
    """Map ZBar's rotated polygon back to the input image for display and scoring."""
    if not polygon:
        return None
    height, width = shape
    x, y = np.asarray(polygon, dtype=np.int32).T
    if rotation == cv.ROTATE_180:
        points = np.column_stack((width - 1 - x, height - 1 - y))
    else:
        points = np.column_stack((y, height - 1 - x))
    hull = cv.convexHull(points)
    return valid_quad(hull, shape) if len(hull) == 4 else None


def read_rotations(reader, gray, timer):
    for index, (rotation, method) in enumerate(ROTATIONS):
        reader.rotation_attempts[index] += 1
        rotated = cv.rotate(gray, rotation)
        symbols = timer.call(reader.decode, rotated, symbols=reader.qr_only)
        if symbols:
            return [Reading(symbol.data, original_quad(symbol.polygon, rotation, gray.shape), method)
                    for symbol in symbols]
    return []


class RotationReader(AdaptiveUNetReader):
    """Keep V2's result and stop at the first rotation that decodes a QR."""

    def __init__(self, model_threads=None):
        super().__init__(model_threads=model_threads)
        self.rotation_attempts = [0] * len(ROTATIONS)

    def read_after_v2_miss(self, frame, timer, *, scene_dark):
        readings = read_rotations(self, self.previous_gray, timer)
        return readings or super().read_after_v2_miss(frame, timer, scene_dark=scene_dark)


if __name__ == "__main__":
    run_reader(partial(RotationReader, model_threads=2), __doc__)
