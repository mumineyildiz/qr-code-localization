"""Use Pyzbar V2 first and run Retinex/U-Net only after a miss in a dark scene."""

from functools import partial

from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_pyzbar_region_retry import RegionDetector
from qr_video_common import run_reader
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness, scene_brightness


class AdaptiveUNetReader(PyzbarReader):
    """Gate the existing model by scene lighting and keep successful V2 reads."""

    retry_method = "pyzbar_retinex_unet"
    use_denoiser = True

    def __init__(self, model_threads=None):
        super().__init__()
        self.detector = RegionDetector(self.detector)
        self.model_threads = model_threads
        self.enhancer = None
        self.attempts = 0

    def read(self, frame, timer, *, scene_dark=None):
        """Accept a precomputed scene decision when `frame` is a cropped ROI."""
        readings = super().read(frame, timer)
        if readings or min(frame.shape[:2]) < 2:
            return readings

        return self.read_after_v2_miss(frame, timer, scene_dark=scene_dark)

    def should_retry_low_light(self, frame, scene_dark):
        if scene_dark is None:
            return is_low_brightness(*scene_brightness(frame))
        # For an ROI, require both the camera scene and the local crop to be dark.
        return scene_dark and is_low_brightness(*grayscale_brightness_metrics(self.previous_gray))

    def read_after_v2_miss(self, frame, timer, *, scene_dark):
        if not self.should_retry_low_light(frame, scene_dark):
            return []

        self.attempts += 1
        return self.retry_low_light(frame, timer)

    def get_enhancer(self):
        if self.enhancer is None:
            from qr_kod_asil_okuma_v2_retinex_unet import RetinexReader

            if self.model_threads is not None:
                import torch

                torch.set_num_threads(self.model_threads)
            self.enhancer = RetinexReader(use_denoiser=self.use_denoiser)
        return self.enhancer

    def retry_low_light(self, frame, timer):
        return self.get_enhancer().retry_enhanced(frame, timer)


if __name__ == "__main__":
    run_reader(partial(AdaptiveUNetReader, model_threads=2), __doc__)
