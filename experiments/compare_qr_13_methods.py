"""Measure 13 QR pipelines on the same annotated ROI stream.

Each video stays on one pinned worker. Shared preprocessing is measured once
per ROI and its measured cost is charged to every pipeline that uses it.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
from types import SimpleNamespace
from time import monotonic

import cv2 as cv
import torch
from openpyxl import load_workbook

from compare_chen_low_light import experiment_jobs, measure_video
from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_pyzbar_region_retry import RegionDetector
from qr_retinex_unet import WEIGHTS, enhance_gray, load_model
from qr_video_common import DecodeTimer
from qr_video_isik_tahmini_hizli import DeferredLowLightGate
from qr_zxing_low_light_retries import lime_gray
from revision_qr_replay import DecoderComparators, add_time, serialize, timed


FAMILIES = ("ZXing-C++", "Pyzbar V2", "OpenCV V2", "WeChatQRCode")
PROPOSED = "Önerilen hızlı ZXing → CLAHE → loşta LIME"
METHODS = tuple(name + suffix for name in FAMILIES for suffix in ("", " + CLAHE + LIME", " + CLAHE + Retinex")) + (PROPOSED,)
PHASES = ("raw", "clahe", "lime", "retinex")
ZERO = (0, 0)


def archive_rows(path):
    """Return the previously verified proposed scores, keyed by physical ROI."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["QR Bölgesi Kareleri"]
        history = defaultdict(dict)
        for video, _, order, frame, _, hit, wrong, lime, symbols, *_ in sheet.iter_rows(min_row=2, values_only=True):
            key = (video, order)
            if frame in history[key]:
                raise ValueError(f"Duplicate ROI in archive: {(video, order, frame)}")
            history[key][frame] = (hit, wrong, lime, json.loads(symbols))
        if sum(map(len, history.values())) != 22801:
            raise ValueError("The proposed reference must contain 22,801 ROI keys.")
        return dict(history)
    finally:
        workbook.close()


class PyzbarPassage:
    """Use V2 on all images, with retries seeded from the same previous raw ROI."""

    def __init__(self):
        self.raw_reader, self.retry_reader = (PyzbarReader(), PyzbarReader())
        for reader in (self.raw_reader, self.retry_reader):
            reader.detector = RegionDetector(reader.detector)

    def start(self, crop):
        self.previous = self.raw_reader.previous_gray, self.raw_reader.regions
        return self.raw_reader.read(crop, DecodeTimer())

    def retry(self, gray):
        self.retry_reader.previous_gray, self.retry_reader.regions = self.previous
        return self.retry_reader.read(cv.cvtColor(gray, cv.COLOR_GRAY2BGR), DecodeTimer())


class Images:
    """Share actual preprocessing results and separately measured costs."""

    def __init__(self, crop, clahe, model):
        self.crop = crop
        self.clahe_operator = clahe
        self.model = model

    @cached_property
    def gray(self):
        return timed(cv.cvtColor, self.crop, cv.COLOR_BGR2GRAY)

    @cached_property
    def clahe(self):
        return timed(self.clahe_operator.apply, self.gray[0])

    @cached_property
    def lime(self):
        (result, converged), cost = timed(lime_gray, self.crop, self.gray[0])
        return result, cost, converged

    @cached_property
    def retinex(self):
        return timed(enhance_gray, self.model, self.crop)


def init_worker(available, slots, models):
    global ENGINE, MODEL, CLAHE, CORE
    CORE = available[slots.get()]
    os.sched_setaffinity(0, {CORE})
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ENGINE = DecoderComparators(SimpleNamespace(skip_zxing=False, wechat_models=models))
    MODEL = load_model()
    CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def classify_decoder(decode, retry, images, half, expected, gate=None):
    raw, raw_time = timed(decode, images.crop)
    base = serialize(raw, half, expected, raw_time)
    if raw:
        return (base, base, base), ("raw", "raw", "raw"), base, "raw", None

    clahe_output, clahe_time = timed(retry, images.clahe[0])
    prefix = add_time(raw_time, images.gray[1], images.clahe[1], clahe_time)
    if clahe_output:
        blend = serialize(clahe_output, half, expected, prefix)
        return (base, blend, blend), ("none", "clahe", "clahe"), blend, "clahe", None

    proposal_gate, gate_time = timed(gate.allows_lime, images.gray[0]) if gate is not None else (False, ZERO)
    lime_input, lime_time, converged = images.lime
    retinex_input, retinex_time = images.retinex
    lime_result, lime_read = timed(retry, lime_input)
    retinex_result, retinex_read = timed(retry, retinex_input)
    lime_cost = add_time(lime_time, lime_read)
    lime = serialize(lime_result, half, expected, add_time(prefix, lime_cost), True)
    retinex = serialize(retinex_result, half, expected, add_time(prefix, retinex_time, retinex_read), True)
    proposal_time = add_time(prefix, gate_time, lime_cost if proposal_gate else ZERO)
    proposal = serialize(lime_result if proposal_gate else [], half, expected, proposal_time, proposal_gate)
    return (base, lime, retinex), ("none", "lime", "retinex"), proposal, "lime" if proposal_gate else "none", converged


def old_benchmarks(path, index, video):
    with gzip.open(path / f"{index:02d}.json.gz", "rt", encoding="utf-8") as source:
        record = json.load(source)
    if record["video"] != video:
        raise ValueError(f"Baseline archive differs for {video}")
    return {p["print_order"]: {r["frame"]: r["methods"] for r in p["frames"]} for p in record["passages"]}


def measured_job(job, args, payloads, earlier_proposed):
    index, video, refs = job
    original = old_benchmarks(args.baseline_records, index, video)
    cv.setRNGSeed(2026 + index)
    names = ("zxing", "v2", "opencv", "wechat")
    for ref in refs:
        order = ref[3]
        proposal_frames = earlier_proposed[order]
        if proposal_frames.keys() != original[order].keys():
            raise ValueError(f"Baseline and proposed ROI keys differ for {(video, order)}")
    changes = [{"count": 0, "first": None} for _ in names]
    adjusted = []
    for ref in refs:
        zxing = {f: x["zxing"] for f, x in original[ref[3]].items()}
        hits = [f for f, r in zxing.items() if r[0]]
        row = list(ref)
        row[10], row[11], row[13] = len(hits), sum(r[1] for r in zxing.values()), min(hits, default=None)
        adjusted.append(tuple(row))
    orders = iter(ref[3] for ref in refs)
    camera_number = -1
    active_gate = None
    setup_times = {}
    checked = set()

    def frame_context(image, regions):
        nonlocal camera_number, active_gate
        camera_number += 1
        if regions:
            active_gate, cost = timed(DeferredLowLightGate, image)
            setup_times[camera_number] = (regions, cost)
        else:
            active_gate = None
        return camera_number

    def read_opencv(image):
        return ENGINE.opencv.read(image, DecodeTimer())

    def measure(reader, crop, half, expected_payload, frame):
        order, pyzbar = reader
        expected = expected_payload.hex()
        key = (video, order, frame)
        images = Images(crop, CLAHE, MODEL)
        decoders = ((ENGINE.read_zxing, ENGINE.read_zxing), (pyzbar.start, pyzbar.retry),
                    (read_opencv, read_opencv), (ENGINE.read_wechat, ENGINE.read_wechat))
        # Rotate the order of decoder families by ROI while preserving raw state per print.
        start = (frame + order) % len(decoders)
        scored = [None] * len(decoders)
        for j in range(len(decoders)):
            i = (start + j) % len(decoders)
            scored[i] = classify_decoder(*decoders[i], images, half, expected, active_gate if i == 0 else None)
        if "scene_dark" in vars(active_gate):
            checked.add(frame)
        proposal, proposal_stage = scored[0][2:4]
        count, cost = setup_times[frame]
        proposal[2] = add_time(proposal[2], tuple(t / count for t in cost))
        known_proposal = earlier_proposed[order].pop(frame)
        if (proposal[0], proposal[1], proposal[3], proposal[4]) != known_proposal:
            raise ValueError(f"Proposed result changed at {key!r}")

        earlier_raw = original[order].pop(frame)
        for i, name in enumerate(names):
            new, old = scored[i][0][0], earlier_raw[name]
            if new[:2] != old[:2] or sorted(new[4]) != sorted(old[4]):
                changes[i]["count"] += 1
                if changes[i]["first"] is None:
                    changes[i]["first"] = [*key, old[:2], new[:2], old[4], new[4]]
            if i == 0 and (new[:2] != old[:2] or sorted(new[4]) != sorted(old[4])):
                raise ValueError(f"ZXing reference changed at {key!r}")
        scores = tuple(s for family in scored for s in family[0]) + (proposal,)
        stages = tuple(s for family in scored for s in family[1]) + (proposal_stage,)
        flags = tuple(family[4] for family in scored)
        return *scores, (stages, flags)

    passages = measure_video((index, video, adjusted), dataset=args.dataset, payloads=payloads,
                             make_readers=lambda: (next(orders), PyzbarPassage()), measure_frame=measure,
                             frame_context=frame_context)
    if any(original.values()) or any(earlier_proposed.values()):
        raise ValueError(f"Unmatched archived ROI keys in {video}")
    out = {"video": video, "index": index, "cpu_core": CORE, "scene_checks": sorted(checked),
           "archive_differences": changes, "passages": passages}
    target = args.checkpoints / f"{index:02}.json.gz"
    temp = target.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(out, stream, separators=(",", ":"), ensure_ascii=False)
    temp.replace(target)
    return video, len(checked), sum(len(series) for _, series in passages), [c["count"] for c in changes]


def manifest(args, cores, jobs):
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    return {"methods": METHODS, "inputs": {name: str(getattr(args, name)) for name in
            ("dataset", "payloads", "reference", "prior", "baseline_records", "wechat_models")},
            "workers": args.workers, "cores": cores, "videos": [j[1] for j in jobs],
            "software": {"python": platform.python_version(), "os": platform.platform(),
                         "opencv": cv.__version__, "torch": torch.__version__,
                         "numpy": version("numpy"), "zxing": version("zxing-cpp"), "pyzbar": version("pyzbar")},
            "files_sha256": {str(p): digest(p) for p in (Path(__file__), args.payloads, args.prior, args.reference,
              WEIGHTS, *sorted(args.wechat_models.glob("*.onnx")))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset", "payloads", "reference", "prior", "baseline-records", "wechat-models", "checkpoints"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--cores", default="0,1,2,3")
    parser.add_argument("--limit", type=int, help="Replay a prefix of the full study for a smoke test.")
    args = parser.parse_args()
    cores = [int(x) for x in args.cores.split(",")][:args.workers]
    if args.workers < 1 or len(set(cores)) != args.workers or not set(cores) <= os.sched_getaffinity(0):
        parser.error("Supply one available CPU identifier per worker.")
    jobs, payloads = experiment_jobs(args, only_light=None)
    if len(jobs) != 72 or sum(len(j[2]) for j in jobs) != 360:
        raise ValueError("Expected exactly 72 videos and 360 reference print passages.")
    archive = archive_rows(args.prior)
    args.checkpoints.mkdir(exist_ok=True, parents=True)
    settings = manifest(args, cores, jobs)
    settings_file = args.checkpoints / "environment.json"
    settings_text = json.dumps(settings, indent=2, ensure_ascii=False, sort_keys=True)
    if settings_file.exists() and settings_file.read_text() != settings_text:
        raise ValueError("Checkpoint configuration differs. Use another directory for a new measurement.")
    settings_file.write_text(settings_text)
    available_jobs = jobs if args.limit is None else jobs[:args.limit]
    pending = [j for j in available_jobs if not (args.checkpoints / f"{j[0]:02}.json.gz").exists()]
    print(f"{len(available_jobs)-len(pending)}/{len(available_jobs)} video; cores {cores}", flush=True)
    ctx = get_context("spawn")
    slots = ctx.Queue()
    for n in range(args.workers):
        slots.put(n)
    start = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=init_worker,
                             initargs=(cores, slots, args.wechat_models)) as pool:
        futures = [pool.submit(measured_job, job, args, payloads,
                              {r[3]: archive[job[1], r[3]] for r in job[2]}) for job in pending]
        for count, f in enumerate(as_completed(futures), len(available_jobs) - len(pending) + 1):
            print(f"{count}/{len(available_jobs)} video | {monotonic()-start:.1f}s", f.result(), flush=True)


if __name__ == "__main__":
    main()
