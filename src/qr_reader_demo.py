#!/usr/bin/env python3
"""New illustrative QR reader, NOT the original TÜBİTAK project implementation."""
import argparse
import cv2


def main():
    p = argparse.ArgumentParser(description="Simple QR camera reader (illustrative)")
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit("Camera could not be opened")
    detector = cv2.QRCodeDetector()
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            payload, points, _ = detector.detectAndDecode(frame)
            if points is not None:
                quad = points.reshape(-1, 2).astype(int)
                cv2.polylines(frame, [quad], True, (0, 255, 0), 2)
            if payload:
                cv2.putText(frame, payload[:100], (12, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                print("QR:", payload)
            cv2.imshow("QR reader demo — not original project code", frame)
            if cv2.waitKey(1) & 0xff == ord('q'):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

