"""Try V2, CLAHE, low-light Retinex, and rotations until a QR is decoded."""

from functools import partial

from qr_kod_asil_okuma_v2_clahe import CLAHEReader
from qr_kod_asil_okuma_v2_dondurme import ROTATIONS, read_rotations
from qr_kod_asil_okuma_v2_retinex_sonra_dondurme import AdaptiveRetinexReader
from qr_pyzbar_region_retry import read_enhanced_region, read_region
from qr_video_common import run_reader


class CLAHERetinexReader(AdaptiveRetinexReader):
    """Read the original first, then try CLAHE and gated Retinex."""

    def __init__(self, model_threads=None):
        super().__init__(model_threads=model_threads)
        self.clahe_reader = CLAHEReader()

    def read_after_v2_miss(self, frame, timer, *, scene_dark):
        gray = self.clahe_reader.process_region(self.previous_gray)
        readings = read_region(self, gray, timer, self.clahe_reader.retry_method)
        if readings:
            return readings

        if self.should_retry_low_light(frame, scene_dark):
            self.attempts += 1
            enhancer = self.get_enhancer()
            gray = enhancer.brighten_gray(frame)
            readings = read_enhanced_region(enhancer, gray, enhancer.detector, timer, self.retry_method)
            if readings:
                return readings

        return self.read_after_enhancement_miss(gray, timer)

    def read_after_enhancement_miss(self, gray, timer):
        return []


class CLAHERetinexRotationReader(CLAHERetinexReader):
    """Rotate the most recent unsuccessful image by 180°, then 90° clockwise."""

    def __init__(self, model_threads=None):
        super().__init__(model_threads=model_threads)
        self.rotation_attempts = [0] * len(ROTATIONS)

    def read_after_enhancement_miss(self, gray, timer):
        return read_rotations(self, gray, timer)


if __name__ == "__main__":
    run_reader(partial(CLAHERetinexRotationReader, model_threads=2), __doc__)
