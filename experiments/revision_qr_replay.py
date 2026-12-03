"""Replay the annotated QR experiment and save per-video, byte-level observations."""

import argparse
from collections import Counter
from functools import partial
import gzip
from hashlib import sha1, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns, thread_time_ns

import cv2 as cv
import numpy as np
from openpyxl import load_workbook

from compare_chen_low_light import experiment_jobs, measure_video
from compare_clahe_retinex import METHODS as ORIGINAL_METHODS, STAGES
from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_kod_asil_okuma_v2_clahe import CLAHEReader
from qr_kod_asil_okuma_v2_retinex_sonra_dondurme import AdaptiveRetinexReader
from qr_pyzbar_region_retry import read_enhanced_region, read_region
from qr_reader_demo_v2 import OpenCVReader
from qr_video_common import DecodeTimer, Reading
from qr_video_isik_tahmini import grayscale_brightness_metrics, scene_brightness


BASE, CLAHE, ADAPTIVE, PROPOSED = ("v2", "clahe", "adaptive", "proposed")
PRIMARY = (BASE, CLAHE, ADAPTIVE, PROPOSED)
HISTORICAL = dict(zip(PRIMARY, ORIGINAL_METHODS))
REFERENCE_COUNTS = dict(zip(PRIMARY, (184, 190, 187, 193)))
SCALED = "proposed_rescaled"
ARMS = ("gray_direct", "gray_warp_threshold", "retinex_direct", "retinex_warp_threshold")
SCENE_EDGES = (120, 160, 200)
ROI_EDGES = (320, 480, 640)
DEFAULT = (80, 135, 160, 480)
SETTINGS = {"reference": DEFAULT}
for column, values in enumerate(((60, 100), (115, 155), (120, 200), (320, 640))):
    for v in values:
        setting = list(DEFAULT)
        setting[column] = v
        SETTINGS[f"{('median', 'p90', 'scene', 'roi')[column]}_{v}"] = tuple(setting)


def timed(call, *args, **kwargs):
    wall = perf_counter_ns()
    cpu = thread_time_ns()
    result = call(*args, **kwargs)
    return result, (thread_time_ns() - cpu, perf_counter_ns() - wall)


def add_time(*items):
    return [sum(t[i] for t in items) for i in range(2)]


def resized(image, edge):
    h, w = image.shape[:2]
    if max(h, w) <= edge:
        return image
    scale = edge / max(h, w)
    return cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)


def scene_metrics(image, edge):
    if edge == 160:
        return scene_brightness(image)
    return grayscale_brightness_metrics(cv.cvtColor(resized(image, edge), cv.COLOR_BGR2GRAY))


def local_metrics(gray, edge):
    if edge == 480:
        return grayscale_brightness_metrics(gray)
    return tuple(float(x) for x in np.percentile(resized(gray, edge), (50, 90)))


def is_dark(values, limits):
    return values[0] <= limits[0] and values[1] <= limits[1]


def serialize(readings, half, expected, times, attempted=False):
    # Match the original centre gate, and retain even the rejected decode bytes.
    symbols = [[r.payload.hex(), r.method,
                bool(r.quad is None or np.linalg.norm(r.quad.mean(axis=0) - half) <= half * .60)]
               for r in readings]
    eligible = [r[0] for r in symbols if r[2]]
    return [expected in eligible, any(p != expected for p in eligible), times, attempted, symbols]


def geometric_reads(reader, gray, matrix, quad, timer):
    edge = reader.patch_size
    patch = cv.warpPerspective(gray, matrix, (edge, edge))
    binary = cv.adaptiveThreshold(patch, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 31, 5)
    symbols = timer.call(reader.decode, reader.with_white_border(binary), symbols=reader.qr_only)
    return [Reading(s.data, quad, "fixed_warp_threshold") for s in symbols]


def fixed_matrix(quad, patch_size):
    if cv.contourArea(quad, oriented=True) < 0:
        quad = np.ascontiguousarray(quad[::-1])
    edge = patch_size - 1
    corners = np.array([[0, 0], [edge, 0], [edge, edge], [0, edge]], dtype=np.float32)
    return cv.getPerspectiveTransform(quad, corners)


def brightness_input(model, frame):
    import torch

    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    with torch.inference_mode():
        improved, _ = model.brighten(image)
    return improved[0].permute(1, 2, 0)


def grayscale_output(rgb, rescaled=False):
    if rescaled:
        rgb = rgb.div(max(1.0, rgb.max().item()))
    output = rgb.clamp(0, 1).mul(255).round().byte().numpy()
    return cv.cvtColor(output, cv.COLOR_RGB2GRAY)


def rectified_quads(dataset, index):
    stem = f"{index:02d}"
    boxes = json.loads((dataset / "identified" / f"{stem}.json").read_text())["boxes"]
    with np.load(dataset / "prepared" / f"{stem}.npz") as data:
        transforms = np.linalg.inv(data["t"])
    return np.array([[cv.perspectiveTransform(np.array([box], dtype=np.float32), t)[0]
                      for t in transforms] for box in boxes])


class DecoderComparators:
    def __init__(self, args):
        self.opencv = OpenCVReader()
        self.zxing = None
        self.wechat = None
        self.wechat_mode = "not requested"
        if not args.skip_zxing:
            import zxingcpp
            self.zxing = zxingcpp
        if args.wechat_models:
            files = ("detect_2026april.onnx", "sr_2026april.onnx")
            paths = [str(args.wechat_models / name) for name in files]
            self.wechat = cv.wechat_qrcode.WeChatQRCode(*paths)
            self.wechat_mode = ["ONNX detection and super-resolution", *paths,
                                f"scale_factor={self.wechat.getScaleFactor()}"]

    def read_zxing(self, crop):
        z = self.zxing
        symbols = z.read_barcodes(crop, formats=z.BarcodeFormat.QRCode, try_rotate=True,
                                  try_downscale=True, try_invert=True, text_mode=z.TextMode.HRI,
                                  binarizer=z.Binarizer.LocalAverage, is_pure=False,
                                  ean_add_on_symbol=z.EanAddOnSymbol.Ignore, return_errors=False, try_denoise=False)
        result = []
        for symbol in symbols:
            p = symbol.position
            quad = np.array([(q.x, q.y) for q in (p.top_left, p.top_right, p.bottom_right, p.bottom_left)])
            result.append(Reading(bytes(symbol.bytes), quad, "zxing_cpp"))
        return result

    def read_wechat(self, crop):
        strings, points = self.wechat.detectAndDecode(crop)
        points = () if points is None else points
        return [Reading(text.encode("utf-8"),
                        np.asarray(points[i]).reshape(4, 2) if i < len(points) and np.asarray(points[i]).size == 8 else None,
                        "wechat") for i, text in enumerate(strings) if text]

    def measure(self, crop, timer):
        methods = {"opencv": timed(self.opencv.read, crop, timer)}
        if self.zxing is not None:
            methods["zxing"] = timed(self.read_zxing, crop)
        if self.wechat is not None:
            methods["wechat"] = timed(self.read_wechat, crop)
        return methods


def measure_pyzbar(reader, clahe_reader, crop, half, expected, quad, scene, timer):
    raw, v2_time = timed(PyzbarReader.read, reader, crop, timer)
    from_clahe, clahe_time = [], (0, 0)
    gray = reader.previous_gray
    if not raw:
        def try_clahe():
            return read_region(clahe_reader, clahe_reader.process_region(gray), timer, clahe_reader.retry_method)
        from_clahe, clahe_time = timed(try_clahe)
    after_clahe = raw or from_clahe
    combined_time = add_time(v2_time, clahe_time)
    metrics = {edge: timed(local_metrics, gray, edge) for edge in ROI_EDGES} if not raw else {}
    gates = {}
    for name, (m, p, scene_edge, roi_edge) in SETTINGS.items():
        scene_values, scene_time = scene[scene_edge]
        scene_dark = is_dark(scene_values, (m, p))
        values, roi_time = metrics[roi_edge] if not raw and scene_dark else (None, (0, 0))
        gates[name] = (values is not None and is_dark(values, (m, p)), scene_time, roi_time)

    default_dark, scene_time, roi_time = gates["reference"]
    harder = default_dark and not after_clahe
    sweep_needed = not after_clahe and any(g[0] for g in gates.values())
    retinex_reads, retinex_time, scaled_reads, scaled_time = [], (0, 0), [], (0, 0)
    arms = {}
    if default_dark or sweep_needed:
        enhancer = reader.get_enhancer()
        rgb, inference_time = timed(brightness_input, enhancer.model, crop)
        clipped, clip_time = timed(grayscale_output, rgb)
        retinex_reads, decode_time = timed(read_enhanced_region, enhancer, clipped, enhancer.detector,
                                           timer, reader.retry_method)
        retinex_time = add_time(inference_time, clip_time, decode_time)
        if harder:
            rescaled, scale_time = timed(grayscale_output, rgb, True)
            scaled_reads, scaled_decode = timed(read_enhanced_region, enhancer, rescaled, enhancer.detector,
                                                timer, reader.retry_method)
            scaled_time = add_time(inference_time, scale_time, scaled_decode)
            matrix, matrix_time = timed(fixed_matrix, quad, reader.patch_size)
            for name, branch, rectified in ((ARMS[0], gray, False), (ARMS[1], gray, True),
                                             (ARMS[2], clipped, False), (ARMS[3], clipped, True)):
                if rectified:
                    result, duration = timed(geometric_reads, reader, branch, matrix, quad, timer)
                    duration = add_time(duration, matrix_time)
                else:
                    result, duration = timed(read_region, reader, branch, timer, name)
                is_retinex_arm = name in ARMS[2:]
                if is_retinex_arm:
                    duration = add_time(duration, inference_time, clip_time)
                arms[name] = serialize(result, half, expected, duration, is_retinex_arm)

    primary = {
        BASE: serialize(raw, half, expected, v2_time),
        CLAHE: serialize(after_clahe, half, expected, combined_time),
        ADAPTIVE: serialize(raw or retinex_reads if default_dark else raw, half, expected,
                            add_time(v2_time, scene_time, roi_time, retinex_time if default_dark else (0, 0)),
                            default_dark),
        PROPOSED: serialize(after_clahe or retinex_reads if harder else after_clahe, half, expected,
                            add_time(combined_time, scene_time, roi_time if not after_clahe else (0, 0),
                                     retinex_time if harder else (0, 0)), harder),
        SCALED: serialize(after_clahe or scaled_reads if harder else after_clahe, half, expected,
                          add_time(combined_time, scene_time, roi_time if not after_clahe else (0, 0),
                                   scaled_time if harder else (0, 0)), harder),
    }
    return primary, arms, {
        "hard": harder, "fixed_quad": quad.tolist() if harder else None,
        "foreground_empty": not bool(after_clahe),
        "scene": scene, "roi_metrics": metrics,
        "retinex": serialize(retinex_reads, half, expected, retinex_time, True) if sweep_needed else None,
        "gates": {name: gate[0] and not after_clahe for name, gate in gates.items()},
    }


def old_rows(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        frame_rows = book["Baskı Kareleri"].iter_rows(values_only=True)
        header = next(frame_rows)
        columns = {name: tuple(header.index(f"{old} / {metric}")
                               for metric in ("doğru", "yanlış içerik", STAGES[1]))
                   for name, old in HISTORICAL.items()}
        cases = {}
        for row in frame_rows:
            key = row[:3]
            if key in cases:
                raise ValueError(f"Duplicate historical ROI: {key!r}")
            cases[key] = {name: [bool(row[i]) for i in idx] for name, idx in columns.items()}
        return cases
    finally:
        book.close()


def replay_video(job, args, payloads, historical, comparators, enhancer):
    index, name, refs = job
    quads = rectified_quads(args.dataset, index)
    frame_index = -1
    passage_index = 0
    frame_results = [[] for _ in refs]
    mismatches = {method: {"count": 0, "first": None} for method in PRIMARY}
    scene = {}

    def make_readers():
        nonlocal passage_index
        reader = AdaptiveRetinexReader(model_threads=1)
        reader.enhancer = enhancer
        passage_index += 1
        return passage_index - 1, reader, CLAHEReader()

    def frame_context(image, regions):
        nonlocal frame_index, scene
        frame_index += 1
        if regions:
            scene = {edge: (metric, [t / regions for t in elapsed]) for edge in SCENE_EDGES
                     for metric, elapsed in (timed(scene_metrics, image, edge),)}
        return frame_index

    def measure(readers, crop, half, payload, current):
        j, reader, clahe_reader = readers
        quad = quads[j, current]
        offset = np.rint(quad.mean(axis=0)).astype(int) - half
        roi_quad = np.ascontiguousarray(quad - offset, dtype=np.float32)
        print_order = refs[j][3]
        key = name, print_order, current
        if key not in historical:
            raise ValueError(f"ROI absent from historical workbook: {key!r}")
        expected = payload.hex()
        timer = DecodeTimer()
        primary, arms, aux = measure_pyzbar(reader, clahe_reader, crop, half, expected, roi_quad, scene, timer)
        for method in PRIMARY:
            got = [primary[method][0], primary[method][1], primary[method][3]]
            previous = historical[key][method]
            if got != previous:
                mismatches[method]["count"] += 1
                if mismatches[method]["first"] is None:
                    mismatches[method]["first"] = [*key, previous, got, expected, primary[method][4]]
        comparison = {method: serialize(result, half, expected, elapsed)
                      for method, (result, elapsed) in comparators.measure(crop, timer).items()}
        frame_results[j].append({"frame": current, "shape": crop.shape[:2], "methods": {**primary, **comparison},
                                 "arms": arms, **aux})
        return (primary[BASE],)

    try:
        measure_video(job, dataset=args.dataset, payloads=payloads, make_readers=make_readers, measure_frame=measure,
                      frame_context=frame_context, preserve_baseline=False)
    except AssertionError as error:
        # The legacy callback can reject a V2 decoding change after all frames are read.
        # Geometry and visibility failures remain hard input errors.
        expected_frames = [list(range(r[6], r[7] + 1)) if r[8] == r[7] - r[6] + 1 else
                           sorted(k[2] for k in historical if k[0] == name and k[1] == r[3]) for r in refs]
        actual_frames = [[case["frame"] for case in series] for series in frame_results]
        if actual_frames != expected_frames or not mismatches[BASE]["count"] or error.args[0] not in {
            (name, r[3]) for r in refs
        }:
            raise
    passage_records = []
    for ref, frames in zip(refs, frame_results):
        title, light, angle, order, print_type, _, first, last, count = ref[:9]
        old = sorted(k[2] for k in historical if k[:2] == (name, order))
        if [case["frame"] for case in frames] != old or len(old) != count:
            raise ValueError(f"Visibility mismatch: {(name, order)!r}")
        passage_records.append({"qr": title, "light": light, "angle": angle, "print_order": order,
                                "print_type": print_type, "first_visible": first, "last_visible": last,
                                "expected_hex": payloads[name.split("_")[2]], "frames": frames})
    return {"video_index": index, "video": name, "video_frames": frame_index + 1,
            "passages": passage_records, "mismatches": mismatches}


def validate_inputs(args, jobs, payloads, historical):
    manifest_path = args.dataset / "git-media.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    missing = []
    chosen = {}
    for job in jobs:
        index, name, refs = job
        stem = f"{index:02d}"
        video = args.dataset / "videos" / f"{stem}.mp4"
        paths = (video, args.dataset / "identified" / f"{stem}.json", args.dataset / "prepared" / f"{stem}.npz")
        absent = [str(path) for path in paths if not path.is_file()]
        expected = payloads.get(name.split("_")[2])
        if not expected:
            absent.append(f'{args.payloads} key "{name.split("_")[2]}"')
        else:
            bytes.fromhex(expected)
        if absent:
            missing.append({"video": name, "missing": absent})
            continue
        sha = sha1()
        size = video.stat().st_size
        sha.update(f"blob {size}\0".encode("ascii"))
        with video.open("rb") as handle:
            for chunk in iter(partial(handle.read, 1024 * 1024), b""):
                sha.update(chunk)
        if manifest and manifest.get(name) != [size, sha.hexdigest()]:
            raise ValueError(f"Original Git blob differs: {video} ({name})")
        counts = Counter(key[1] for key in historical if key[0] == name)
        if counts != {r[3]: r[8] for r in refs}:
            raise ValueError(f"Historical row counts differ for {name}: {counts}")
        chosen[index] = {"video": name, "mp4": str(video), "quad": str(paths[1]), "transform": str(paths[2]),
                         "size": size, "git_blob_sha1": sha.hexdigest(),
                         "reference_hash_matched": bool(manifest)}
    return chosen, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "payloads", "reference", "historical", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--wechat-models", type=Path)
    parser.add_argument("--skip-zxing", action="store_true")
    parser.add_argument("--limit", type=int, help="Number of videos for a smoke test")
    parser.add_argument("--resume", action="store_true", help="Continue using the exact recorded run configuration")
    args = parser.parse_args()
    import torch
    import pyzbar
    from pyzbar.wrapper import zbar_function
    from ctypes import c_int, POINTER, c_uint, byref
    from qr_retinex_unet import WEIGHTS

    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    zbar_version = zbar_function("zbar_version", c_int, POINTER(c_uint), POINTER(c_uint))
    major, minor = c_uint(), c_uint()
    zbar_version(byref(major), byref(minor))
    jobs, payloads = experiment_jobs(args, only_light=None)
    if len(jobs) != 72 or sum(len(job[2]) for job in jobs) != 360:
        raise ValueError("Dataset and original workbook must list 72 videos and 360 passages")
    historical = old_rows(args.historical)
    if len(historical) != 22801:
        raise ValueError("Historical workbook must contain 22,801 unique ROI keys")
    files, missing = validate_inputs(args, jobs, payloads, historical)
    comparators = DecoderComparators(args)
    enhancer = AdaptiveRetinexReader(model_threads=1).get_enhancer()
    metadata = {
        "command": [sys.executable, *sys.argv], "platform": platform.platform(),
        "cpu": subprocess.check_output(["lscpu"], text=True), "memory": Path("/proc/meminfo").read_text().splitlines()[0],
        "affinity": subprocess.check_output(["taskset", "-pc", str(os.getpid())], text=True).strip(),
        "software": {"python": platform.python_version(), "opencv": cv.__version__,
                     "opencv_distribution": version("opencv-contrib-python-headless"),
                     "torch": torch.__version__, "numpy": np.__version__, "pyzbar": pyzbar.__version__,
                     "zbar_api": f"{major.value}.{minor.value}",
                     "zxing_cpp": version("zxing-cpp") if comparators.zxing else None,
                     "openpyxl": version("openpyxl")},
        "workers": 1, "opencv_threads": cv.getNumThreads(), "pytorch_threads": torch.get_num_threads(),
        "pytorch_interop_threads": torch.get_num_interop_threads(),
        "wechat": comparators.wechat_mode,
        "wechat_files_sha256": {str(p): sha256(p.read_bytes()).hexdigest()
                                for p in sorted(args.wechat_models.iterdir()) if p.is_file()} if args.wechat_models else {},
        "weights": str(WEIGHTS), "weights_sha256": sha256(WEIGHTS.read_bytes()).hexdigest(),
        "thread_environment": {n: os.getenv(n) for n in
                               ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                "OPENCV_FFMPEG_THREADS", "LD_LIBRARY_PATH", "LIBRARY_PATH")},
        "threshold_settings": SETTINGS, "historical": str(args.historical), "reference": str(args.reference),
        "dataset": str(args.dataset), "payloads": str(args.payloads),
        "git_manifest": str(args.dataset / "git-media.json"), "files": files, "missing": missing,
        "times": "Nanoseconds in pairs [thread CPU, monotonic wall]. The run has one worker.",
        "geometry": "Original measure_video crops. For fixed arms: identified quads projected by inverse prepared transforms and translated into ROI coordinates.",
    }
    args.output.mkdir(parents=True, exist_ok=args.resume)
    raw = args.output / "video_records"
    raw.mkdir(exist_ok=args.resume)
    env_path = args.output / "environment.json"
    if args.resume and env_path.exists():
        original = json.loads(env_path.read_text())
        fingerprint = ("software", "wechat_files_sha256", "weights_sha256", "thread_environment", "dataset",
                       "files", "historical", "reference", "payloads", "wechat")
        for key in fingerprint:
            if json.dumps(original[key], sort_keys=True) != json.dumps(metadata[key], sort_keys=True):
                raise ValueError(f"Resume configuration differs: {key}")
    else:
        env_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    for number, job in enumerate((j for j in jobs[:args.limit] if j[0] in files), 1):
        target = raw / f"{job[0]:02d}.json.gz"
        if args.resume and target.is_file():
            continue
        result = replay_video(job, args, payloads, historical, comparators, enhancer)
        temporary = target.with_suffix(".tmp")
        with gzip.open(temporary, "wt", compresslevel=3, encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(target)
        print(f"{number}/{args.limit or len(files)} {job[1]} ROIs={sum(len(p['frames']) for p in result['passages'])} "
              f"diffs={ {k: v['count'] for k, v in result['mismatches'].items()} }", flush=True)


if __name__ == "__main__":
    main()
