"""Pyzbar V2 with a learned Retinex/U-Net retry for low-brightness frames."""

import torch

from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_pyzbar_region_retry import RegionDetector, read_enhanced_region
from qr_retinex_unet import WEIGHTS, enhance_gray, load_model
from qr_video_common import run_reader
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness


class RetinexReader(PyzbarReader):
    """Preserve V2 reads and enhance a dark region only when V2 returns nothing."""

    def __init__(self, use_denoiser=True, weights=WEIGHTS):
        super().__init__()
        self.detector = RegionDetector(self.detector)
        self.model = load_model(weights)
        self.use_denoiser = use_denoiser
        self.retry_method = "pyzbar_retinex_unet" if use_denoiser else "pyzbar_retinex"
        self.attempts = 0

    def brighten_gray(self, frame):
        return enhance_gray(self.model, frame, use_denoiser=self.use_denoiser)

    def read(self, frame, timer):
        readings = super().read(frame, timer)
        if readings or min(frame.shape[:2]) < 2:
            return readings
        if not is_low_brightness(*grayscale_brightness_metrics(self.previous_gray)):
            return readings

        return self.retry_enhanced(frame, timer)

    def retry_enhanced(self, frame, timer):
        """Decode after enhancement when the caller has chosen to retry."""
        self.attempts += 1
        enhanced = self.brighten_gray(frame)
        return read_enhanced_region(self, enhanced, self.detector, timer, self.retry_method)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run_reader(RetinexReader, __doc__)
