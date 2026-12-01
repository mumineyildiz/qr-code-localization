"""Video input, passage timing and CSV output shared by the V2 QR readers."""

import argparse
import csv
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional

import cv2 as cv
import numpy as np


@dataclass
class Reading:
    payload: bytes
    quad: Optional[np.ndarray]
    method: str


class DecodeTimer:
    def __init__(self):
        self.seconds = 0.0

    def call(self, decoder, *args, **kwargs):
        start = perf_counter()
        try:
            return decoder(*args, **kwargs)
        finally:
            self.seconds += perf_counter() - start


def detect_quads(detector, image):
    found, quads = detector.detectMulti(image)
    if found and quads is not None:
        return list(quads)
    found, quad = detector.detect(image)
    return [quad.reshape(4, 2)] if found and quad is not None else []


def run_reader(reader_factory, description):
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="Path to an MP4 or other video")
    source.add_argument("--camera", type=int, default=0, help="Camera index")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--show", dest="show", action="store_true", help="Display frames (q to stop)")
    display.add_argument("--no-show", dest="show", action="store_false", help="Disable frame display")
    parser.set_defaults(show=None)
    parser.add_argument("--fps", type=float, help="Override the source video frame rate")
    parser.add_argument("--csv", type=Path, help="Write frame timings and decode events to a new CSV")
    expected = parser.add_mutually_exclusive_group()
    expected.add_argument("--expected-text", help="Independently verified expected QR text")
    expected.add_argument("--expected-hex", help="Expected QR bytes in hexadecimal")
    parser.add_argument("--first-visible-frame", type=int, help="0-based frame of first visibility")
    parser.add_argument("--last-visible-frame", type=int, help="Last visible frame, inclusive")
    args = parser.parse_args()
    if args.show is None:
        args.show = args.video is None

    if args.fps is not None and (args.video is None or not np.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps requires a video and a finite positive value")
    if args.first_visible_frame is not None and (
        args.video is None or args.first_visible_frame < 0
        or (args.expected_text is None and args.expected_hex is None)
    ):
        parser.error("--first-visible-frame requires a video, an expected payload and a nonnegative index")
    if args.last_visible_frame is not None and (
        args.first_visible_frame is None or args.last_visible_frame < args.first_visible_frame
    ):
        parser.error("--last-visible-frame must be at or after --first-visible-frame")
    payload = None
    if args.expected_text is not None:
        payload = args.expected_text.encode("utf-8")
    if args.expected_hex is not None:
        try:
            payload = bytes.fromhex(args.expected_hex)
        except ValueError:
            parser.error("--expected-hex must contain valid hexadecimal bytes")
    if payload == b"":
        parser.error("the expected payload must be nonempty")

    if args.video is not None and not args.video.is_file():
        parser.error(f"video file not found: {args.video}")
    if args.csv is not None and args.csv.exists():
        parser.error(f"CSV already exists: {args.csv}")
    reader = reader_factory()
    capture = cv.VideoCapture(str(args.video) if args.video is not None else args.camera)
    try:
        if not capture.isOpened():
            raise SystemExit("Could not open the video or camera.")
        fps = args.fps or (capture.get(cv.CAP_PROP_FPS) if args.video is not None else None)
        if fps is not None and (not np.isfinite(fps) or fps <= 0):
            raise SystemExit("Source frame rate is unavailable. Specify it with --fps.")
        with ExitStack() as stack:
            writer = None
            if args.csv is not None:
                try:
                    output = stack.enter_context(args.csv.open("x", encoding="utf-8", newline=""))
                except OSError as exc:
                    raise SystemExit(f"Could not create CSV: {exc}") from exc
                writer = csv.writer(output)
                writer.writerow([
                    "frame_index", "video_time_s", "event_type", "method", "payload_hex",
                    "matches_expected", "decode_ms", "processing_ms",
                ])
            process_frames(capture, reader, args, fps, payload, writer)
    finally:
        capture.release()
        if args.show:
            cv.destroyAllWindows()


def process_frames(capture, reader, args, fps, expected, writer):
    processing_times = []
    decode_times = []
    frames_with_reading = 0
    first_match = None
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            if not processing_times or args.video is None:
                raise SystemExit("Could not read a frame from the input.")
            break

        frame_index = len(processing_times)
        timer = DecodeTimer()
        start = perf_counter()
        readings = reader.read(frame, timer)
        processing_ms = (perf_counter() - start) * 1000
        decode_ms = timer.seconds * 1000
        processing_times.append(processing_ms)
        decode_times.append(decode_ms)
        frames_with_reading += bool(readings)
        video_time = f"{frame_index / fps:.6f}" if fps is not None else ""
        within_passage = (
            (args.first_visible_frame is None or frame_index >= args.first_visible_frame)
            and (args.last_visible_frame is None or frame_index <= args.last_visible_frame)
        )

        for reading in readings:
            matches = expected is not None and reading.payload == expected
            if matches and within_passage and first_match is None:
                first_match = frame_index
            if writer is not None:
                writer.writerow([
                    frame_index, video_time, "decode", reading.method, reading.payload.hex(),
                    int(matches) if expected is not None else "", f"{decode_ms:.6f}", f"{processing_ms:.6f}",
                ])
            if args.show and reading.quad is not None:
                quad = np.rint(reading.quad).astype(np.int32)
                cv.polylines(frame, [quad], True, (0, 255, 0), 2)
                origin = (int(quad[:, 0].min()), max(18, int(quad[:, 1].min()) - 5))
                label = reading.payload.decode("utf-8", errors="replace")[:100]
                cv.putText(frame, label, origin, cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 0), 1)
        if writer is not None and not readings:
            writer.writerow([frame_index, video_time, "no_decode", "", "", "",
                             f"{decode_ms:.6f}", f"{processing_ms:.6f}"])

        if args.show:
            cv.imshow("QR reader V2", frame)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break

    print(f"Frames processed: {len(processing_times)}")
    print(f"Frames with at least one decoded QR: {frames_with_reading}")
    for label, values in (("QR decoder time", decode_times), ("QR processing time", processing_times)):
        median, p95 = np.percentile(values, [50, 95])
        print(f"{label} per frame: median {median:.3f} ms, p95 {p95:.3f} ms")
    if expected is None:
        return
    if first_match is not None:
        print(f"First matching decode: frame {first_match}")
        if args.first_visible_frame is not None:
            latency_s = (first_match - args.first_visible_frame) / fps
            print(f"First-visible-to-correct-decode latency: {latency_s:.6f} s")
    elif args.first_visible_frame is not None and (
        len(processing_times) <= args.first_visible_frame
        or (args.last_visible_frame is not None and len(processing_times) <= args.last_visible_frame)
    ):
        print("No matching decode in processed frames. The annotated passage was not fully processed.")
    else:
        print("No matching decode in the evaluation window.")
