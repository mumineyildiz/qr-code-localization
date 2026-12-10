"""Time the CLAHE and dim-only LIME ablations alongside both ZXing anchors."""

import argparse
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

import cv2 as cv
from openpyxl import load_workbook
import torch

from benchmark_qr_matched_runs import METHODS as MAIN_METHODS, Pipeline, ZERO
from compare_chen_low_light import experiment_jobs, measure_video
from compare_zxing_clahe_lime import CLAHE, DARK, PROPOSED as ARCHIVE_LIME, RAW
from compare_zxing_single_run import archive_rows
from qr_video_isik_tahmini_hizli import DeferredLowLightGate
from qr_zxing_low_light_retries import lime_gray
from revision_qr_replay import add_time, serialize, timed


METHODS = (RAW, CLAHE, "ZXing-C++ + LIME in dim", "AdaptLIME-QR")
CONDITIONAL = (2, 3)


class SingleEnhancement:
    def __init__(self, decoder, use_clahe):
        self.decode = decoder
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_clahe else None

    def passage(self):
        return self.read

    def read(self, crop, gate):
        readings = self.decode(crop)
        if readings:
            return readings, "Raw"
        if self.clahe is not None:
            gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
            contrasted = self.decode(self.clahe.apply(gray))
            return contrasted, "CLAHE" if contrasted else "None"
        if not gate.scene_dark:
            return [], "None"
        gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        if not gate.allows_lime(gray):
            return [], "None"
        enhanced, _ = lime_gray(crop, gray)
        return self.decode(enhanced), "LIME"


def run_video(job, args, repeat, payloads, readers, historic):
    index, video, refs = job
    cv.setRNGSeed(2026 + index)
    orders = iter(ref[3] for ref in refs)
    frame_number = -1
    visited = {ref[3]: set() for ref in refs}

    def context(image, count):
        nonlocal frame_number
        frame_number += 1
        gates = [timed(DeferredLowLightGate, image) if count and i in CONDITIONAL else (None, ZERO)
                 for i in range(len(METHODS))]
        return frame_number, count, gates

    def read(passage, crop, half, payload, frame_context):
        order, pipelines = passage
        frame, count, gates = frame_context
        ref = historic[video, order][frame]
        if frame in visited[order]:
            raise ValueError(f"Duplicate ROI at {(video, order, frame)}")
        visited[order].add(frame)
        start = (frame + order + 3 * repeat) % len(METHODS)
        expected = payload.hex()
        scores = [None] * len(METHODS)
        for offset in range(len(METHODS)):
            i = (start + offset) % len(METHODS)
            gate, setup = gates[i]
            (readings, stage), clocks = timed(pipelines[i], crop, gate)
            clocks = add_time(clocks, tuple(t / count for t in setup))
            score = serialize(readings, half, expected, clocks, stage == "LIME")
            if (*score[:2], *score[3:]) != ref[i]:
                raise ValueError(f"{METHODS[i]} differs from validated decoding at {(video, order, frame)}")
            scores[i] = (stage, *score)
        return (False, False), *scores

    adjusted = []
    for ref in refs:
        row = list(ref)
        row[10], row[11], row[13] = 0, 0, None
        adjusted.append(tuple(row))
    measured = measure_video((index, video, adjusted), dataset=args.dataset, payloads=payloads,
                             make_readers=lambda: (next(orders), [r.passage() for r in readers]),
                             measure_frame=read, frame_context=context, preserve_baseline=False)
    for ref in refs:
        if visited[ref[3]] != historic[video, ref[3]].keys():
            raise ValueError(f"Missing historical ROI at {(video, ref[3])}")
    return {"iteration": repeat, "index": index, "video": video, "cpu": args.cpu,
            "passes": [(ref, [(row[0], *row[3:]) for row in rows]) for ref, rows in measured]}


def anchors(workbook_path):
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        rows = workbook["Tekrarlar"].iter_rows(min_row=2, values_only=True)
        readings = {(group, method): {} for group in ("Tümü", "Loş") for method in (RAW, "AdaptLIME-QR")}
        for n, group, method, _, _, _, _, _, _, seconds, *_ in rows:
            if (group, method) in readings:
                readings[group, method][n] = seconds
        if any(v.keys() != set(range(1, 6)) for v in readings.values()):
            raise ValueError("Expected all five timing measurements for both main-experiment anchors.")
        return {group: {method: list(readings[group, method][i] for i in range(1, 6))
                        for method in (RAW, "AdaptLIME-QR")} for group in ("Tümü", "Loş")}
    finally:
        workbook.close()


def manifest(args, jobs, historic):
    main = json.loads(args.main_manifest.read_text())
    cpu = next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    environment = {"python": platform.python_version(), "linux": platform.platform(), "opencv": cv.__version__,
                   "zxing-cpp": version("zxing-cpp"), "pyzbar": version("pyzbar"), "torch": torch.__version__,
                   "numpy": version("numpy"), "opencv_threads": cv.getNumThreads(), "torch_threads": torch.get_num_threads()}
    videos = [j[1] for j in jobs]
    if (main["methods"], main["cpu"], main["affinity"], main["cpu_model"], main["environment"], main["videos"]) != (
        list(MAIN_METHODS), args.cpu, [args.cpu], cpu, environment, videos
    ):
        raise ValueError("The experiment machine, runtime or video set differs from the main experiment.")
    for path in (args.reference, args.payloads, Path(__file__).parent / "benchmark_qr_matched_runs.py"):
        verified = [h for p, h in main["sha256"].items() if Path(p).name == path.name]
        if verified != [sha256(path.read_bytes()).hexdigest()]:
            raise ValueError(f"The experimental reference or anchor implementation differs for {path}")
    reference = {}
    for i, method in enumerate(METHODS):
        counts = [0, 0, 0, 0]
        for (video, _), rows in historic.items():
            hits = sum(scores[i][0] for scores in rows.values())
            counts[0] += hits > 0
            counts[2] += hits
            if "_Loş_" in video:
                counts[1] += hits > 0
                counts[3] += hits
        reference[method] = counts
    sources = (Path(__file__), Path(__file__).parent / "benchmark_qr_matched_runs.py", args.reference,
               args.payloads, args.decode_reference, args.main_manifest, args.main_report)
    return {"study": "zxing_ablation_anchors", "methods": METHODS, "cpu": args.cpu, "cpu_model": cpu,
            "affinity": sorted(os.sched_getaffinity(0)), "environment": environment, "arguments": vars(args),
            "videos": videos, "table_reference": reference, "anchor_times": anchors(args.main_report),
            "command": shlex.join([sys.executable, *sys.argv]),
            "sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "reference", "payloads", "decode-reference", "main-manifest", "main-report", "checkpoints"):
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
    historic = archive_rows(args.decode_reference, (RAW, CLAHE, ARCHIVE_LIME, DARK), "LIME çağrısı")
    if len(jobs) != 72 or sum(len(refs) for _, _, refs in jobs) != 360:
        raise ValueError("Expected all 72 videos and 360 print passes.")
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    file = args.checkpoints / "environment.json"
    settings = json.dumps(manifest(args, jobs, historic), default=str, ensure_ascii=False, indent=2, sort_keys=True)
    if file.exists() and file.read_text() != settings:
        raise ValueError("The requested setup differs from the existing checkpoint metadata.")
    file.write_text(settings)
    begin = monotonic()
    for repeat in range(1, args.repetitions + 1):
        folder = args.checkpoints / f"repeat-{repeat:02}"
        folder.mkdir(exist_ok=True)
        raw = Pipeline(MAIN_METHODS.index(RAW), None, None)
        adapt = Pipeline(MAIN_METHODS.index("AdaptLIME-QR"), None, None)
        readers = (raw, SingleEnhancement(raw.decode, True), SingleEnhancement(raw.decode, False), adapt)
        started = monotonic()
        for i, video, refs in jobs:
            target = folder / f"{i:02}.json.gz"
            if target.exists():
                continue
            data = run_video((i, video, refs), args, repeat, payloads, readers, historic)
            temp = target.with_suffix(".tmp")
            with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
                json.dump(data, stream, ensure_ascii=False, separators=(",", ":"))
            temp.replace(target)
            print(f"{repeat}/{args.repetitions} | {i+1:02}/72 | {monotonic()-started:.1f}s | {video}", flush=True)
        print(f"Repeat {repeat} finished | {monotonic()-begin:.1f}s cumulative", flush=True)


if __name__ == "__main__":
    main()
