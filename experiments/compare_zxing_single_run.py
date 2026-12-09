"""Time the six ZXing configurations from Tables I and II on one pinned CPU."""

import argparse
from collections import defaultdict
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
from compare_zxing_clahe_lime import ANY_LIGHT, CLAHE, DARK, PROPOSED as LIME_ONLY, RAW
from qr_retinex_unet import WEIGHTS, enhance_gray, load_model
from qr_video_isik_tahmini_hizli import DeferredLowLightGate
from qr_zxing_clahe_lime_hizli import ZxingClaheLimeReader
from qr_zxing_low_light_retries import lime_gray
from revision_qr_replay import DecoderComparators, add_time, serialize, timed


RETINEX = "ZXing-C++ → CLAHE → loşta Retinex"
METHODS = (RAW, CLAHE, "ZXing-C++ → loşta LIME", ANY_LIGHT, RETINEX, "AdaptLIME-QR")
CONDITIONAL = (2, 4, 5)
LIME_ARCHIVE_NAMES = (RAW, CLAHE, LIME_ONLY, ANY_LIGHT, DARK)
ZERO = (0, 0)


def archive_rows(path, names, trigger_field):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["QR Bölgesi Kareleri"].values
        header = next(rows)
        columns = [[header.index(f"{name} / {field}") for field in
                    ("doğru", "yanlış", trigger_field, "çıktı (hex)")] for name in names]
        archive = defaultdict(dict)
        for row in rows:
            video, order, frame = row[:3]
            record = archive[video, order]
            if frame in record:
                raise ValueError(f"Repeated ROI in {path}: {(video, order, frame)}")
            record[frame] = tuple((row[a], row[b], row[c], json.loads(row[d])) for a, b, c, d in columns)
        if sum(len(group) for group in archive.values()) != 22801:
            raise ValueError(f"Expected 22,801 reference ROIs in {path}")
        return archive
    finally:
        workbook.close()


class Readers:
    def __init__(self):
        self.decode = DecoderComparators(SimpleNamespace(skip_zxing=False, wechat_models=None)).read_zxing
        self.model = load_model()
        self.clahe = [cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) for _ in range(3)]
        self.proposed = ZxingClaheLimeReader(self.decode)

    def run(self, method, crop, gate):
        if method == 5:
            result = self.proposed.read_roi(crop, gate)
            return result.readings, result.stage

        readings = self.decode(crop)
        if readings:
            return readings, "ZXing"
        if method == 0:
            return [], "Boş"
        if method == 2 and not gate.scene_dark:
            return [], "Boş"

        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        if method != 2:
            clahe_index = {1: 0, 3: 1, 4: 2}[method]
            readings = self.decode(self.clahe[clahe_index].apply(gray))
            if readings:
                return readings, "CLAHE"
        if method == 1 or (gate is not None and not gate.allows_lime(gray)):
            return [], "Boş"
        if method == 4:
            return self.decode(enhance_gray(self.model, crop)), "Retinex"
        enhanced, _ = lime_gray(crop, gray)
        return self.decode(enhanced), "LIME"


def run_video(job, args, payloads, reader, lime_reference, retinex_reference):
    index, video, refs = job
    cv.setRNGSeed(2026 + index)
    adjusted = []
    for ref in refs:
        key = video, ref[3]
        lime = lime_reference[key]
        retinex = retinex_reference[key]
        if lime.keys() != retinex.keys():
            raise ValueError(f"Reference ROI keys differ at {key}")
        correct = [frame for frame, results in lime.items() if results[0][0]]
        row = list(ref)
        row[10], row[11], row[13] = len(correct), sum(r[0][1] for r in lime.values()), min(correct, default=None)
        adjusted.append(tuple(row))

    orders = iter(ref[3] for ref in refs)
    frame_number = -1
    inspected = [set() for _ in METHODS]

    def frame_context(image, count):
        nonlocal frame_number
        frame_number += 1
        gates = [timed(DeferredLowLightGate, image) if count and i in CONDITIONAL else (None, ZERO)
                 for i in range(len(METHODS))]
        return frame_number, count, gates

    def measure(order, crop, half, payload, context):
        frame, count, gates = context
        key = video, order
        raw, clahe, lime_only, always, proposed = lime_reference[key][frame]
        historical = (raw, clahe, lime_only, always, retinex_reference[key][frame][0], proposed)
        start = (frame + order) % len(METHODS)
        measured = [None] * len(METHODS)
        stages = [None] * len(METHODS)
        for offset in range(len(METHODS)):
            i = (start + offset) % len(METHODS)
            gate, opening = gates[i]
            (reads, stage), cost = timed(reader.run, i, crop, gate)
            cost = add_time(cost, tuple(t / count for t in opening))
            result = serialize(reads, half, payload.hex(), cost, stage in ("LIME", "Retinex"))
            if (*result[:2], *result[3:]) != historical[i]:
                raise ValueError(f"{METHODS[i]} differs from historical decode at {(*key, frame)}: "
                                 f"{(*result[:2], *result[3:])!r} != {historical[i]!r}")
            measured[i] = result
            stages[i] = stage
            if gate is not None and "scene_dark" in vars(gate):
                inspected[i].add(frame)
        return *measured, stages

    passages = measure_video((index, video, adjusted), dataset=args.dataset, payloads=payloads,
                             make_readers=lambda: next(orders), measure_frame=measure, frame_context=frame_context)
    trimmed = []
    for ref, series in passages:
        expected_frames = lime_reference[video, ref[3]].keys()
        if {row[0] for row in series} != expected_frames:
            raise ValueError(f"Incomplete ROI series at {(video, ref[3])}")
        trimmed.append((ref, [(row[0], None, *row[2:]) for row in series]))
    return {"index": index, "video": video, "cpu": args.cpu, "passages": trimmed,
            "scene_checks": [len(frames) for frames in inspected]}


def manifest(args, jobs):
    sources = (Path(__file__), args.reference, args.payloads, args.lime_reference, args.retinex_reference, WEIGHTS)
    cpu_model = next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name"))
    return {"methods": METHODS, "videos": [job[1] for job in jobs], "cpu": args.cpu, "cpu_model": cpu_model,
            "affinity": sorted(os.sched_getaffinity(0)), "command": shlex.join([sys.executable, *sys.argv]),
            "inputs": vars(args), "environment": {"python": platform.python_version(), "os": platform.platform(),
            "opencv": cv.__version__, "zxing-cpp": version("zxing-cpp"), "torch": torch.__version__,
            "opencv_threads": cv.getNumThreads(), "torch_threads": torch.get_num_threads()},
            "sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "reference", "payloads", "lime-reference", "retinex-reference", "checkpoints"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    if os.sched_getaffinity(0) != {args.cpu}:
        parser.error("Start the benchmark with taskset pinned to the requested logical CPU.")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs, payloads = experiment_jobs(args, only_light=None)
    if len(jobs) != 72 or sum(len(refs) for _, _, refs in jobs) != 360:
        raise ValueError("Expected 72 videos and 360 passages.")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    saved = args.checkpoints / "environment.json"
    settings = json.dumps(manifest(args, jobs), default=str, indent=2, ensure_ascii=False, sort_keys=True)
    if saved.exists() and saved.read_text() != settings:
        raise ValueError("Checkpoint settings differ. Choose a different output directory.")
    saved.write_text(settings)
    lime = archive_rows(args.lime_reference, LIME_ARCHIVE_NAMES, "LIME çağrısı")
    retinex = archive_rows(args.retinex_reference, (RETINEX,), "çağrıldı")
    reader = Readers()
    begin = monotonic()
    print(f"CPU {args.cpu}; {len(METHODS)} directly timed pipelines", flush=True)
    for i, video, refs in jobs:
        target = args.checkpoints / f"{i:02}.json.gz"
        if target.exists():
            continue
        data = run_video((i, video, refs), args, payloads, reader, lime, retinex)
        temporary = target.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
            json.dump(data, stream, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(target)
        print(f"{i + 1}/72 video | {monotonic() - begin:.1f}s | {video}", flush=True)


if __name__ == "__main__":
    main()
