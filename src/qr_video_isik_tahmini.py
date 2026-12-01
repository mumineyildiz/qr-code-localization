"""Estimate low image brightness from video pixels without using recording labels."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


DEFAULT_MEDIAN_LIMIT = 80
DEFAULT_P90_LIMIT = 135
SCENE_THUMBNAIL_EDGE = 160


def brightness_metrics(frame, roi=None):
    """Return the 50th and 90th brightness percentiles on a 0–255 scale."""
    if roi is not None:
        x, y, width, height = roi
        frame_height, frame_width = frame.shape[:2]
        if x + width > frame_width or y + height > frame_height:
            raise ValueError(f"ROI is outside the {frame_width} × {frame_height} frame.")
        frame = frame[y:y + height, x:x + width]
    return grayscale_brightness_metrics(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))


def grayscale_brightness_metrics(gray):
    """Measure brightness on an already converted grayscale frame."""
    height, width = gray.shape
    if max(height, width) > 480:
        scale = 480 / max(height, width)
        gray = cv.resize(
            gray, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv.INTER_AREA,
        )
    median, p90 = np.percentile(gray, [50, 90])
    return float(median), float(p90)


def is_low_brightness(median, p90, median_limit=DEFAULT_MEDIAN_LIMIT, p90_limit=DEFAULT_P90_LIMIT):
    return median <= median_limit and p90 <= p90_limit


def scene_brightness(frame):
    """Measure brightness on a thumbnail of the full camera frame."""
    height, width = frame.shape[:2]
    scale = min(1.0, SCENE_THUMBNAIL_EDGE / max(height, width))
    if scale < 1:
        frame = cv.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv.INTER_AREA)
    return grayscale_brightness_metrics(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))


def estimate_video(path, roi, sample_count, median_limit, p90_limit, min_dark_share):
    capture = cv.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        total = capture.get(cv.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(total) or total < 1:
            raise ValueError("Video frame count is unavailable.")
        count = int(total)
        indices = set(np.rint(np.linspace(0, count - 1, min(count, sample_count))).astype(int))
        samples = []
        # Some MP4s cannot seek to their last frame even though sequential decoding succeeds.
        for index in range(count):
            if not capture.grab():
                raise ValueError(f"Video ended at frame {index} before its reported frame count.")
            if index not in indices:
                continue
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                raise ValueError(f"Cannot read frame {index}.")
            median, p90 = brightness_metrics(frame, roi)
            samples.append((median, p90, is_low_brightness(median, p90, median_limit, p90_limit)))
    finally:
        capture.release()

    dark_share = sum(dark for _, _, dark in samples) / len(samples)
    return {
        "low_light_estimate": dark_share >= min_dark_share,
        "sampled_frames": len(samples),
        "low_brightness_frame_share": round(dark_share, 4),
        "median_of_frame_medians_0_255": round(float(np.median([x[0] for x in samples])), 2),
        "median_of_frame_p90_0_255": round(float(np.median([x[1] for x in samples])), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Optional fixed region in pixels of the decoded frame")
    parser.add_argument("--samples", type=int, default=16, help="Number of evenly spaced frames")
    parser.add_argument("--median-limit", type=float, default=DEFAULT_MEDIAN_LIMIT, help="Median brightness cutoff (0–255)")
    parser.add_argument("--p90-limit", type=float, default=DEFAULT_P90_LIMIT, help="90th percentile brightness cutoff (0–255)")
    parser.add_argument("--min-dark-share", type=float, default=0.60, help="Minimum dark-frame share (0–1)")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not 0 <= args.median_limit <= args.p90_limit <= 255:
        parser.error("brightness cutoffs must be ordered within 0–255")
    if not 0 < args.min_dark_share <= 1:
        parser.error("--min-dark-share must be greater than 0 and at most 1")
    if args.roi is not None and (min(args.roi[:2]) < 0 or min(args.roi[2:]) < 1):
        parser.error("--roi requires nonnegative X/Y and positive WIDTH/HEIGHT")
    if not args.video.is_file():
        parser.error(f"video file not found: {args.video}")

    try:
        result = estimate_video(
            args.video, args.roi, args.samples, args.median_limit, args.p90_limit, args.min_dark_share
        )
    except (ValueError, cv.error) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
