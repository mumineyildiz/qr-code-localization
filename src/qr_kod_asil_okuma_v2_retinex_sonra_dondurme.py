"""Run V2, brighten a dark input with Retinex, then rotate on a remaining miss."""

from functools import partial

from qr_kod_asil_okuma_v2_adaptif_unet import AdaptiveUNetReader
from qr_kod_asil_okuma_v2_dondurme import ROTATIONS, read_rotations
from qr_pyzbar_region_retry import read_enhanced_region
from qr_video_common import run_reader


class AdaptiveRetinexReader(AdaptiveUNetReader):
    """Use the learned illumination stage of the existing model."""

    retry_method = "pyzbar_retinex"
    use_denoiser = False


class RetinexThenRotationReader(AdaptiveRetinexReader):
    """Rotate the last decoded image, keeping the original when Retinex is skipped."""

    def __init__(self, model_threads=None):
        super().__init__(model_threads=model_threads)
        self.rotation_attempts = [0] * len(ROTATIONS)

    def read_after_v2_miss(self, frame, timer, *, scene_dark):
        gray = self.previous_gray
        if self.should_retry_low_light(frame, scene_dark):
            self.attempts += 1
            enhancer = self.get_enhancer()
            gray = enhancer.brighten_gray(frame)
            readings = read_enhanced_region(enhancer, gray, enhancer.detector, timer, self.retry_method)
            if readings:
                return readings
        return read_rotations(self, gray, timer)


if __name__ == "__main__":
    run_reader(partial(RetinexThenRotationReader, model_threads=2), __doc__)
