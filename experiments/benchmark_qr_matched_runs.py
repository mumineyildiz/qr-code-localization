"""Replay all Table I configurations with the same direct timing protocol."""

import argparse
from functools import partial
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import sys
from time import monotonic
from types import SimpleNamespace

import cv2 as cv
from openpyxl import load_workbook
import torch

from compare_chen_low_light import experiment_jobs, measure_video
from compare_qr_13_methods import PyzbarPassage
from qr_kod_asil_okuma_v2_retinex_unet import RetinexReader
from qr_pyzbar_region_retry import read_enhanced_region, read_region
from qr_retinex_unet import WEIGHTS, enhance_gray, load_model
from qr_video_common import DecodeTimer
from qr_video_isik_tahmini_hizli import DeferredLowLightGate
from qr_zxing_clahe_lime_hizli import ZxingClaheLimeReader
from qr_zxing_low_light_retries import lime_gray
from revision_qr_replay import DecoderComparators, add_time, serialize, timed


FAMILIES = ("Pyzbar V2", "OpenCV V2", "ZXing-C++", "WeChatQRCode")
METHODS = tuple(family + suffix for family in FAMILIES
                for suffix in ("", " + CLAHE + LIME", " + CLAHE + Retinex")) + ("AdaptLIME-QR",)
CONDITIONAL = (2, 5, 8, 11, 12)
ZERO = (0, 0)


class Pipeline:
    def __init__(self, index, model, wechat_models):
        self.family = FAMILIES[index // 3] if index < 12 else FAMILIES[2]
        self.kind = ("plain", "lime", "retinex")[index % 3] if index < 12 else "adaptive_lime"
        self.model = model
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.legacy = self.family == FAMILIES[0] and self.kind == "retinex"
        self.enhancer = RetinexReader(use_denoiser=False) if self.legacy else None
        if self.family != FAMILIES[0]:
            engine = DecoderComparators(SimpleNamespace(skip_zxing=self.family != FAMILIES[2],
                                                       wechat_models=wechat_models if self.family == FAMILIES[3] else None))
            if self.family == FAMILIES[1]:
                self.decode = lambda image: engine.opencv.read(image, DecodeTimer())
            elif self.family == FAMILIES[2]:
                self.decode = engine.read_zxing
            else:
                self.decode = engine.read_wechat
            if self.kind == "adaptive_lime":
                self.adapt = ZxingClaheLimeReader(self.decode)

    def passage(self):
        if self.kind == "adaptive_lime":
            return self.adaptive
        if self.family != FAMILIES[0]:
            return partial(self.read, self.decode, self.decode, None)
        tracker = PyzbarPassage()
        return partial(self.read, tracker.start, tracker.retry, tracker)

    def adaptive(self, crop, gate):
        result = self.adapt.read_roi(crop, gate)
        return result.readings, result.stage

    def read(self, decode, retry, tracker, crop, gate):
        readings = decode(crop)
        if readings or self.kind == "plain":
            return readings, "Raw" if readings else "None"

        gray = tracker.raw_reader.previous_gray if self.legacy else cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        contrasted = self.clahe.apply(gray)
        if self.legacy:
            readings = read_region(tracker.raw_reader, contrasted, DecodeTimer(), "pyzbar_region_clahe")
        else:
            readings = retry(contrasted)
        if readings:
            return readings, "CLAHE"

        if self.kind == "lime":
            enhanced, _ = lime_gray(crop, gray)
            return retry(enhanced), "LIME"
        if not gate.allows_lime(gray):
            return [], "None"
        enhanced = enhance_gray(self.model, crop)
        if self.legacy:
            return read_enhanced_region(self.enhancer, enhanced, self.enhancer.detector, DecodeTimer(),
                                        "pyzbar_retinex"), "Retinex"
        return retry(enhanced), "Retinex"


def table_reference(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        references = list(book["Tablo I"].iter_rows(min_row=2, values_only=True))
    finally:
        book.close()
    if tuple(row[0] for row in references) != METHODS:
        raise ValueError("Expected the 13 Table I configurations in canonical order.")
    return {row[0]: row[1:5] for row in references}


def measure_one(job, args, repeat, payloads, readers):
    index, name, refs = job
    cv.setRNGSeed(2026 + index)
    order = iter(ref[3] for ref in refs)
    frame_counter = -1

    def frame_context(image, count):
        nonlocal frame_counter
        frame_counter += 1
        gates = [timed(DeferredLowLightGate, image) if count and m in CONDITIONAL else (None, ZERO)
                 for m in range(len(METHODS))]
        return frame_counter, count, gates

    def measure(passage, crop, half, expected, context):
        print_order, pipelines = passage
        frame, count, gates = context
        start = (frame + print_order + 3 * repeat) % len(METHODS)
        expected_hex = expected.hex()
        out = [None] * len(METHODS)
        for k in range(len(METHODS)):
            m = (start + k) % len(METHODS)
            gate, setup = gates[m]
            (symbols, stage), duration = timed(pipelines[m], crop, gate)
            duration = add_time(duration, tuple(t / count for t in setup))
            score = serialize(symbols, half, expected_hex, duration, stage in ("LIME", "Retinex"))
            out[m] = (stage, *score)
        return (False, False), *out

    adjusted = []
    for ref in refs:
        row = list(ref)
        row[10], row[11], row[13] = 0, 0, None
        adjusted.append(tuple(row))
    measured = measure_video((index, name, adjusted), dataset=args.dataset, payloads=payloads,
                             make_readers=lambda: (next(order), [reader.passage() for reader in readers]),
                             measure_frame=measure, frame_context=frame_context, preserve_baseline=False)
    return {"iteration": repeat, "index": index, "video": name, "cpu": args.cpu,
            "passes": [(ref, [(row[0], *row[3:]) for row in rows]) for ref, rows in measured]}


def describe_cpu():
    """x86 lists 'model name'; Raspberry Pi (ARM) lists only 'Model'."""
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    for key in ("model name", "Model"):
        for line in lines:
            if line.partition(":")[0].strip() == key:
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def manifest(args, jobs):
    sources = (Path(__file__), args.reference, args.payloads, args.table_reference, WEIGHTS,
               *sorted(args.wechat_models.glob("*.onnx")))
    environment = {"python": platform.python_version(), "linux": platform.platform(), "opencv": cv.__version__,
                   "zxing-cpp": version("zxing-cpp"), "pyzbar": version("pyzbar"), "numpy": version("numpy"),
                   "torch": torch.__version__, "opencv_threads": cv.getNumThreads(),
                   "torch_threads": torch.get_num_threads()}
    cpu_model = describe_cpu()
    return {"methods": METHODS, "environment": environment, "cpu": args.cpu, "cpu_model": cpu_model,
            "affinity": sorted(os.sched_getaffinity(0)), "command": shlex.join([sys.executable, *sys.argv]),
            "arguments": vars(args), "videos": [j[1] for j in jobs],
            "table_reference": table_reference(args.table_reference),
            "sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "reference", "payloads", "table-reference", "wechat-models", "checkpoints"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if os.sched_getaffinity(0) != {args.cpu} or args.repetitions < 1:
        parser.error("Pin the process to one logical CPU and request at least one repetition.")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs, payloads = experiment_jobs(args, only_light=None)
    if len(jobs) != 72 or sum(len(refs) for _, _, refs in jobs) != 360:
        raise ValueError("Expected the complete dataset of 72 videos and 360 print passes.")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    metadata = args.checkpoints / "environment.json"
    settings = json.dumps(manifest(args, jobs), default=str, indent=2, ensure_ascii=False, sort_keys=True)
    if metadata.exists() and metadata.read_text() != settings:
        raise ValueError("The requested setup differs from the existing checkpoint metadata.")
    metadata.write_text(settings)
    model = load_model()
    all_start = monotonic()
    for t in range(1, args.repetitions+1):
        folder = args.checkpoints / f"repeat-{t:02}"
        folder.mkdir(exist_ok=True)
        if len(list(folder.glob("*.json.gz"))) == 72:
            continue
        readers = [Pipeline(i, model, args.wechat_models) for i in range(len(METHODS))]
        started = monotonic()
        print(f"Repeat {t}/{args.repetitions} | 13 independently timed methods on CPU {args.cpu}", flush=True)
        for i, name, refs in jobs:
            target = folder / f"{i:02}.json.gz"
            if target.exists():
                continue
            data = measure_one((i, name, refs), args, t, payloads, readers)
            temp = target.with_suffix(".tmp")
            with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as file:
                json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
            temp.replace(target)
            print(f"{t}/{args.repetitions} | {i+1:02}/72 | {monotonic()-started:.1f}s | {name}", flush=True)
        print(f"Repeat {t} finished | {monotonic()-all_start:.1f}s since process start", flush=True)


if __name__ == "__main__":
    main()
