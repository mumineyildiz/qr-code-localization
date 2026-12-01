"""OpenCV baseline for reading QR text from a camera or video."""

import cv2 as cv

from qr_video_common import Reading, detect_quads, run_reader


class OpenCVReader:
    def __init__(self):
        self.detector = cv.QRCodeDetector()

    def read(self, frame, timer):
        return self.read_image(frame, timer, "opencv")

    def read_image(self, frame, timer, method):
        readings = []
        for quad in detect_quads(self.detector, frame):
            try:
                payload, _ = timer.call(self.detector.decode, frame, quad.reshape(1, 4, 2))
            except UnicodeDecodeError:
                # OpenCV's Python binding exposes text. Continue reading other symbols.
                continue
            if payload:
                readings.append(Reading(payload.encode("utf-8"), quad, method))
        return readings


if __name__ == "__main__":
    run_reader(OpenCVReader, __doc__)
