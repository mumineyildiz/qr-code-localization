"""Read QR codes with OpenCV, using learned Retinex illumination in low light."""

from functools import partial

from qr_reader_demo_v2 import OpenCVReader
from qr_video_common import run_reader
from qr_video_isik_tahmini import brightness_metrics, is_low_brightness, scene_brightness


class OpenCVRetinexReader(OpenCVReader):
    """Add Retinex after a miss, or before decoding if retinex_first is enabled."""

    def __init__(self, *, retinex_first=False, model_threads=None):
        super().__init__()
        self.retinex_first = retinex_first
        self.model_threads = model_threads
        self.enhanced_reader = OpenCVReader()
        self.enhance_frame = None

    def should_enhance(self, frame, scene_dark):
        if min(frame.shape[:2]) < 2:
            return False
        if scene_dark is None:
            return is_low_brightness(*scene_brightness(frame))
        return scene_dark and is_low_brightness(*brightness_metrics(frame))

    def read_enhanced(self, frame, timer):
        if self.enhance_frame is None:
            import torch

            from qr_retinex_unet import enhance_gray, load_model

            if self.model_threads is not None:
                torch.set_num_threads(self.model_threads)
            self.enhance_frame = partial(enhance_gray, load_model())
        gray = self.enhance_frame(frame)
        return self.enhanced_reader.read_image(gray, timer, "opencv_retinex")

    def read(self, frame, timer, *, scene_dark=None):
        if self.retinex_first:
            if self.should_enhance(frame, scene_dark):
                return self.read_enhanced(frame, timer)
            return super().read(frame, timer)

        original = super().read(frame, timer)
        if not original and self.should_enhance(frame, scene_dark):
            return self.read_enhanced(frame, timer)
        return original


if __name__ == "__main__":
    run_reader(partial(OpenCVRetinexReader, model_threads=2), __doc__)
