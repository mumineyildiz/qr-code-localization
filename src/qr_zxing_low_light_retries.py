"""Low-light QR region enhancement for independent ZXing-C++ retry experiments."""

from collections import deque
from functools import lru_cache

import cv2 as cv
import numpy as np

from qr_video_common import Reading


SAUVOLA_WINDOW = 31
SAUVOLA_K = 0.2
SAUVOLA_RANGE = 128.0
LIME_EDGE = 64
LIME_ALPHA = 0.15
LIME_EPSILON = 0.05
LIME_SIGMA = 2.0
LIME_GAMMA = 0.8
LIME_MAX_ITERATIONS = 300
LIME_RELATIVE_RESIDUAL = 1e-4
PIXELS_PER_MODULE = 6
QUIET_MODULES = 4
MAX_FRAMES = 5
MIN_FRAMES = 3


def sauvola(gray):
    """Binarize using the local mean and standard deviation."""
    pixels = gray.astype(np.float32)
    size = (SAUVOLA_WINDOW, SAUVOLA_WINDOW)
    mean = cv.boxFilter(pixels, -1, size, borderType=cv.BORDER_REFLECT_101)
    square_mean = cv.sqrBoxFilter(pixels, cv.CV_32F, size, borderType=cv.BORDER_REFLECT_101)
    sigma = np.sqrt(np.maximum(square_mean - mean * mean, 0))
    threshold = mean * (1 + SAUVOLA_K * (sigma / SAUVOLA_RANGE - 1))
    return cv.compare(pixels, threshold, cv.CMP_GT)


def illumination_weights(difference):
    average = cv.GaussianBlur(difference, (0, 0), LIME_SIGMA, borderType=cv.BORDER_REFLECT_101)
    return LIME_ALPHA / ((np.abs(average) + LIME_EPSILON) * (np.abs(difference) + LIME_EPSILON))


def refined_illumination(initial):
    """Solve the coarse Strategy III weighted least-squares system with Jacobi PCG."""
    initial = initial.astype(np.float64)
    right = illumination_weights(np.diff(initial, axis=1))
    down = illumination_weights(np.diff(initial, axis=0))
    diagonal = np.ones_like(initial)
    diagonal[:, :-1] += right
    diagonal[:, 1:] += right
    diagonal[:-1, :] += down
    diagonal[1:, :] += down

    def apply_matrix(x):
        h = right * (x[:, :-1] - x[:, 1:])
        v = down * (x[:-1, :] - x[1:, :])
        y = x.copy()
        y[:, :-1] += h
        y[:, 1:] -= h
        y[:-1, :] += v
        y[1:, :] -= v
        return y

    estimate = initial.copy()
    residual = initial - apply_matrix(estimate)
    tolerance = LIME_RELATIVE_RESIDUAL * max(float(np.linalg.norm(initial)), 1e-6)
    preconditioned = residual / diagonal
    direction = preconditioned.copy()
    product = float(np.vdot(residual, preconditioned))
    for _ in range(LIME_MAX_ITERATIONS):
        if float(np.linalg.norm(residual)) <= tolerance:
            break
        applied = apply_matrix(direction)
        step = product / float(np.vdot(direction, applied))
        estimate += step * direction
        residual -= step * applied
        preconditioned = residual / diagonal
        next_product = float(np.vdot(residual, preconditioned))
        direction = preconditioned + (next_product / product) * direction
        product = next_product

    converged = float(np.linalg.norm(initial - apply_matrix(estimate))) <= 1.1 * tolerance
    return estimate, converged


def lime_gray(crop, gray):
    """Return grayscale LIME enhancement and the coarse solver convergence flag."""
    blue, green, red = cv.split(crop)
    initial = cv.max(cv.max(blue, green), red).astype(np.float32) / 255
    height, width = gray.shape
    scale = min(1.0, LIME_EDGE / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    small = cv.resize(initial, size, interpolation=cv.INTER_AREA)
    illumination, converged = refined_illumination(small)
    full = cv.resize(illumination, (width, height), interpolation=cv.INTER_LINEAR)
    enhanced = gray / np.clip(full, 1 / 255, 1) ** LIME_GAMMA
    return np.rint(np.clip(enhanced, 0, 255)).astype(np.uint8), converged


@lru_cache(maxsize=8)
def grid_geometry(modules):
    edge = modules * PIXELS_PER_MODULE
    last = edge - 0.5
    corners = np.float32([[-0.5, -0.5], [last, -0.5], [last, last], [-0.5, last]])
    hann = cv.createHanningWindow((edge, edge), cv.CV_32F)
    return edge, corners, hann


def rectified_evidence(gray, quad, modules):
    edge, corners, _ = grid_geometry(modules)
    warp = cv.getPerspectiveTransform(quad, corners)
    image = cv.warpPerspective(gray, warp, (edge, edge), borderMode=cv.BORDER_REPLICATE).astype(np.float32)
    size = 3 * PIXELS_PER_MODULE + 1
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (size, size))
    black = cv.GaussianBlur(cv.erode(image, kernel), (0, 0), PIXELS_PER_MODULE / 2)
    white = cv.GaussianBlur(cv.dilate(image, kernel), (0, 0), PIXELS_PER_MODULE / 2)
    contrast = white - black
    evidence = (image - (black + white) * 0.5) / np.maximum(contrast, 12)
    return evidence, np.clip(contrast / 48, 0, 1)


def sample_modules(evidence, contrast, modules):
    span = PIXELS_PER_MODULE
    center = slice(span // 2 - 1, span // 2 + 1)
    return (evidence * contrast).reshape(modules, span, modules, span)[:, center, :, center].mean(axis=(1, 3))


def decode_modules(decode, votes, quad):
    binary = np.where(votes > 0, 255, 0).astype(np.uint8)
    padded = cv.copyMakeBorder(binary, *([QUIET_MODULES] * 4), cv.BORDER_CONSTANT, value=255)
    tile = cv.resize(padded, None, fx=PIXELS_PER_MODULE, fy=PIXELS_PER_MODULE, interpolation=cv.INTER_NEAREST)
    _, corners, _ = grid_geometry(len(votes))
    back = cv.getPerspectiveTransform(corners + QUIET_MODULES * PIXELS_PER_MODULE, quad)
    return [Reading(r.payload, cv.perspectiveTransform(np.float32([r.quad]), back)[0], r.method)
            for r in decode(tile)]


class ModuleHistory:
    """Keep at most five consecutive ROIs of one physical print, including the current one."""

    def __init__(self, modules):
        self.modules = modules
        self.frames = deque(maxlen=MAX_FRAMES)

    def remember(self, frame, crop):
        if self.frames and self.frames[-1][0] + 1 != frame:
            self.frames.clear()
        self.frames.append((frame, crop))

    def retry(self, quad_at):
        _, _, window = grid_geometry(self.modules)
        frame, crop = self.frames[-1]
        quad = quad_at(frame)
        current, weight = rectified_evidence(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), quad, self.modules)
        current_votes = sample_modules(current, weight, self.modules)
        votes = current_votes.copy()
        accepted = [frame]
        windowed_current = current * window
        for old_frame, old_crop in list(self.frames)[:-1]:
            previous, previous_weight = rectified_evidence(
                cv.cvtColor(old_crop, cv.COLOR_BGR2GRAY), quad_at(old_frame), self.modules)
            (dx, dy), response = cv.phaseCorrelate(previous * window, windowed_current)
            if not (response >= 0.15 and max(abs(dx), abs(dy)) <= PIXELS_PER_MODULE * 0.65):
                continue
            shift = np.float32([[1, 0, dx], [0, 1, dy]])
            size = current.shape[::-1]
            aligned = cv.warpAffine(previous, shift, size, borderMode=cv.BORDER_REPLICATE)
            aligned_weight = cv.warpAffine(previous_weight, shift, size, borderMode=cv.BORDER_REPLICATE)
            votes += sample_modules(aligned, aligned_weight, self.modules)
            accepted.append(old_frame)
        return votes, current_votes, sorted(accepted), quad
