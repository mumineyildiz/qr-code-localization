"""End-to-end (full-frame) timing of the Table 1 configurations.

Every video frame passes through a QR localization stage and then through the
unchanged ROI pipelines of ``benchmark_qr_matched_runs.Pipeline``. The reference
annotations are used only for scoring (which print a read belongs to), never to
place or size a region of interest (ROI).

Localizers (--localizer)
  detect  OpenCV ``QRCodeDetector`` (detectMulti, then detect) on the grayscale
          frame scaled to --detect-edge px on its long side. If it finds nothing
          and the scene is dim, the search runs once more on the CLAHE image.
          Each detection becomes a square ROI of side 1.28 x the longer side of
          its quadrilateral (the margin of the ROI-level experiment). ROIs are
          linked across frames into tracks so that each track keeps a fixed ROI
          size and its own per-method reader state.
  full    No localization: the whole frame is the ROI and each decoder searches
          it itself. Expensive for the enhancement chains; use with --methods.

Timing: thread CPU time on one pinned core (as in the ROI-level experiment).
Per frame and method: localization time (shared by all methods) + the sum of the
ROI pipeline times in that frame. Video decoding is timed separately and is not
part of the frame time.

Output: one JSON.GZ per video in --output, environment.json, and summary.csv
(written by --summarize, or automatically after the last video).
"""

import argparse
import csv
import gzip
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shlex
import sys
from time import monotonic, perf_counter_ns, thread_time_ns

import cv2 as cv
import numpy as np

from benchmark_qr_matched_runs import CONDITIONAL, METHODS, Pipeline, describe_cpu  # also puts src/ on sys.path
from compare_chen_low_light import experiment_jobs
from qr_kod_asil_okuma_v2 import overlaps, valid_quad
from qr_retinex_unet import WEIGHTS, load_model
from qr_video_common import detect_quads
from qr_video_isik_tahmini_hizli import DeferredLowLightGate, is_dark_scene, resize_long_edge


FRAME_BUDGET_MS = 1000 / 30
HALF_FACTOR = 0.64      # ROI half-side / longer quad side, as in compare_chen_low_light.measure_video
TRACK_GAP = 2           # frames a ROI track survives without a matching detection
DIM = "Loş"
WECHAT = {9, 10, 11}


def timed(call, *args):
    wall, cpu = perf_counter_ns(), thread_time_ns()
    result = call(*args)
    return result, thread_time_ns() - cpu, perf_counter_ns() - wall


class Localizer:
    def __init__(self, edge):
        self.edge = edge
        self.detector = cv.QRCodeDetector()
        self.clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __call__(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        small = resize_long_edge(gray, self.edge)
        scale = np.array([gray.shape[1] / small.shape[1], gray.shape[0] / small.shape[0]], dtype=np.float32)
        quads = detect_quads(self.detector, small)
        if not quads and is_dark_scene(image):
            quads = detect_quads(self.detector, self.clahe.apply(small))
        found = []
        for quad in quads:
            quad = valid_quad(np.asarray(quad, dtype=np.float32).reshape(4, 2) * scale, gray.shape)
            if quad is not None and not any(overlaps(quad, other) for other in found):
                found.append(quad)
        return found


class Track:
    def __init__(self, center, half, pipelines, frame):
        self.center, self.half, self.frame = center, half, frame
        self.passages = [pipeline.passage() for pipeline in pipelines]


def crop_roi(image, center, half):
    height, width = image.shape[:2]
    x, y = int(round(center[0])), int(round(center[1]))
    left, right, top, bottom = x - half, x + half, y - half, y + half
    crop = image[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
    return cv.copyMakeBorder(crop, max(-top, 0), max(bottom - height, 0), max(-left, 0), max(right - width, 0),
                             cv.BORDER_CONSTANT, value=(255, 255, 255))


def assign_tracks(tracks, quads, frame, pipelines):
    """Link detections to live tracks by nearest centre; open a track for each unmatched one."""
    live = [t for t in tracks if frame - t.frame <= TRACK_GAP]
    used, assigned = set(), []
    for quad in quads:
        center = quad.mean(axis=0)
        half = int(np.ceil(np.ptp(quad, axis=0).max() * HALF_FACTOR))
        best, distance = None, None
        for k, track in enumerate(live):
            d = float(np.linalg.norm(center - track.center))
            if k not in used and d <= track.half * 0.5 and (distance is None or d < distance):
                best, distance = k, d
        if best is None:
            live.append(Track(center, half, pipelines, frame))
            best = len(live) - 1
        used.add(best)
        live[best].center, live[best].frame = center, frame
        assigned.append(live[best])
    return live, assigned


def print_boxes(dataset, stem):
    """Reference print quadrilaterals per frame: only used to attribute reads to prints."""
    reference_boxes = json.loads((dataset / "identified" / f"{stem}.json").read_text())["boxes"]
    with np.load(dataset / "prepared" / f"{stem}.npz") as annotations:
        width, height = int(annotations["width"]), int(annotations["height"])
        transforms = np.linalg.inv(annotations["t"])
    boxes = np.array([[cv.perspectiveTransform(np.array([box], dtype=np.float32), m)[0] for m in transforms]
                      for box in reference_boxes])
    visible = (boxes >= 0).all(axis=(2, 3)) & (boxes < [width, height]).all(axis=(2, 3))
    return boxes, visible


def owner(point, boxes, visible, frame):
    """Index of the fully visible print whose reference quadrilateral contains the point, else -1."""
    for j in np.flatnonzero(visible[:, frame]):
        if cv.pointPolygonTest(boxes[j, frame].astype(np.float32), (float(point[0]), float(point[1])), False) >= 0:
            return int(j)
    return -1


def measure_video(job, args, payloads, pipelines, selected, localizer):
    index, name, refs = job
    stem = f"{index:02d}"
    expected = bytes.fromhex(payloads[name.split("_")[2]])
    boxes, visible = print_boxes(args.dataset, stem)
    if len(refs) != len(boxes) or len(refs) != 5:
        raise ValueError(f"{name}: expected five print passes")
    for j, ref in enumerate(refs):
        window = np.flatnonzero(visible[j])
        if not len(window) or (window[0], window[-1], len(window)) != tuple(ref[6:9]):
            raise ValueError(f"{name}: annotation window of print {ref[3]} differs from the reference workbook")
    count = len(selected)
    record = {"index": index, "video": name, "lighting": refs[0][1], "localizer": args.localizer,
              "passes": [[ref[3], ref[1], int(ref[6]), int(ref[7])] for ref in refs],
              "decode_cpu": [], "loc_cpu": [], "loc_wall": [], "rois": [], "rois_on_print": [],
              "methods": {METHODS[m]: {"cpu": [], "wall": [], "correct": [], "wrong": [], "enhanced": 0,
                                       "pass_first": [None] * len(refs)} for m in selected}}
    tracks = []
    capture = cv.VideoCapture(str(args.dataset / "videos" / f"{stem}.mp4"))
    if not capture.isOpened():
        raise OSError(f"Cannot open {name}")
    frame = 0
    try:
        while True:
            (ok, image), decode_cpu, _ = timed(capture.read)
            if not ok:
                break
            if frame >= visible.shape[1]:
                raise ValueError(f"{name}: more frames than annotated")
            record["decode_cpu"].append(decode_cpu)
            if args.localizer == "detect":
                quads, loc_cpu, loc_wall = timed(localizer, image)
                tracks, assigned = assign_tracks(tracks, quads, frame, pipelines)
                rois = [(crop_roi(image, t.center, t.half), t, owner(t.center, boxes, visible, frame))
                        for t in assigned]
            else:
                loc_cpu = loc_wall = 0
                if not tracks:
                    tracks = [Track(np.zeros(2), 0, pipelines, frame)]
                rois = [(image, tracks[0], None)]
            record["loc_cpu"].append(loc_cpu)
            record["loc_wall"].append(loc_wall)
            record["rois"].append(len(rois))
            record["rois_on_print"].append(sum(r[2] is not None and r[2] >= 0 for r in rois))
            gates = {m: DeferredLowLightGate(image) for m in selected if m in CONDITIONAL}
            cpu, wall = [0] * count, [0] * count
            correct, wrong = [False] * count, [False] * count
            for step in range(count):
                k = (frame + step) % count      # rotate the method order frame by frame
                m = selected[k]
                for crop, track, roi_owner in rois:
                    (readings, stage), c, w = timed(track.passages[k], crop, gates.get(m))
                    cpu[k] += c
                    wall[k] += w
                    record["methods"][METHODS[m]]["enhanced"] += stage in ("LIME", "Retinex")
                    for reading in readings:
                        if reading.payload != expected:
                            wrong[k] = True
                            continue
                        correct[k] = True
                        j = roi_owner
                        if j is None:     # full frame: attribute by the reading's position
                            visible_now = np.flatnonzero(visible[:, frame])
                            if reading.quad is not None:
                                j = owner(np.asarray(reading.quad, dtype=np.float32).reshape(-1, 2).mean(axis=0),
                                          boxes, visible, frame)
                            else:
                                j = int(visible_now[0]) if len(visible_now) == 1 else -1
                        first = record["methods"][METHODS[m]]["pass_first"]
                        if j >= 0 and first[j] is None:
                            first[j] = frame
            for k, m in enumerate(selected):
                entry = record["methods"][METHODS[m]]
                entry["cpu"].append(cpu[k])
                entry["wall"].append(wall[k])
                if correct[k]:
                    entry["correct"].append(frame)
                if wrong[k]:
                    entry["wrong"].append(frame)
            frame += 1
    finally:
        capture.release()
    if frame != visible.shape[1]:
        raise ValueError(f"{name}: decoded {frame} frames, annotations have {visible.shape[1]}")
    record["frames"] = frame
    return record


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def manifest(args, jobs, selected):
    sources = [Path(__file__), args.reference, args.payloads, WEIGHTS]
    if args.wechat_models is not None:
        sources += sorted(args.wechat_models.glob("*.onnx"))
    import torch
    environment = {"python": platform.python_version(), "platform": platform.platform(), "opencv": cv.__version__,
                   "zxing-cpp": package_version("zxing-cpp"), "pyzbar": package_version("pyzbar"),
                   "numpy": package_version("numpy"), "torch": torch.__version__,
                   "opencv_threads": cv.getNumThreads(), "torch_threads": torch.get_num_threads()}
    return {"study": "end_to_end", "methods": [METHODS[m] for m in selected], "localizer": args.localizer,
            "detect_edge": args.detect_edge, "half_factor": HALF_FACTOR, "track_gap": TRACK_GAP,
            "environment": environment, "cpu": args.cpu, "cpu_model": describe_cpu(),
            "affinity": sorted(os.sched_getaffinity(0)), "command": shlex.join([sys.executable, *sys.argv]),
            "videos": [j[1] for j in jobs],
            "sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in sources}}


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def summarize(folder, expect_videos=72):
    meta = json.loads((folder / "environment.json").read_text())
    files = sorted(folder.glob("[0-9][0-9].json.gz"))
    if len(files) != expect_videos:
        raise SystemExit(f"{len(files)}/{expect_videos} videos finished; summary not written.")
    records = []
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            records.append(json.load(file))
    rows = []
    header = ["Işık", "Yöntem", "Kare", "Doğru geçiş", "Toplam geçiş", "Doğru okunan kare", "Yanlış okunan kare",
              "İyileştirme çağrısı", "Toplam CPU (s)", "Kare CPU ortalama (ms)", "Kare CPU medyan (ms)",
              "Kare CPU P95 (ms)", "Kare CPU P99 (ms)", "CPU ile FPS (1000/ortalama)",
              "33,3 ms içinde kalan kare (%)", "Lokalizasyon payı (%)"]
    for group in ("Tümü", DIM):
        chosen = [r for r in records if group == "Tümü" or r["lighting"] == DIM]
        if not chosen:
            continue
        loc = np.concatenate([np.asarray(r["loc_cpu"], dtype=np.float64) for r in chosen]) / 1e6
        decode = np.concatenate([np.asarray(r["decode_cpu"], dtype=np.float64) for r in chosen]) / 1e6
        passes = sum(len(r["passes"]) for r in chosen)
        for name in meta["methods"]:
            frame_ms = np.concatenate([np.asarray(r["loc_cpu"], dtype=np.float64)
                                       + np.asarray(r["methods"][name]["cpu"], dtype=np.float64)
                                       for r in chosen]) / 1e6
            hits = sum(first is not None for r in chosen for first in r["methods"][name]["pass_first"])
            rows.append([group, name, len(frame_ms), hits, passes,
                         sum(len(r["methods"][name]["correct"]) for r in chosen),
                         sum(len(r["methods"][name]["wrong"]) for r in chosen),
                         sum(r["methods"][name]["enhanced"] for r in chosen),
                         round(frame_ms.sum() / 1000, 3), round(frame_ms.mean(), 3),
                         round(percentile(frame_ms, 50), 3), round(percentile(frame_ms, 95), 3),
                         round(percentile(frame_ms, 99), 3), round(1000 / frame_ms.mean(), 2),
                         round(100 * float((frame_ms <= FRAME_BUDGET_MS).mean()), 2),
                         round(100 * loc.sum() / frame_ms.sum(), 2) if frame_ms.sum() else None])
        if loc.sum() > 0:
            rows.append([group, "Yalnız lokalizasyon", len(loc), None, passes, None, None, None,
                         round(loc.sum() / 1000, 3), round(loc.mean(), 3), round(percentile(loc, 50), 3),
                         round(percentile(loc, 95), 3), round(percentile(loc, 99), 3),
                         round(1000 / loc.mean(), 2) if loc.mean() else None,
                         round(100 * float((loc <= FRAME_BUDGET_MS).mean()), 2), 100.0])
        rows.append([group, "Video çözme (kare süresine dahil değil)", len(decode), None, None, None, None, None,
                     round(decode.sum() / 1000, 3), round(decode.mean(), 3), round(percentile(decode, 50), 3),
                     round(percentile(decode, 95), 3), round(percentile(decode, 99), 3), None, None, None])
        rois = sum(sum(r["rois"]) for r in chosen)
        on_print = sum(sum(r["rois_on_print"]) for r in chosen)
        print(f"[{group}] ROI count {rois}, of which on a fully visible print {on_print}")
    out = folder / "summary.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    for row in rows:
        print(" | ".join("" if v is None else str(v) for v in row))
    print(f"Summary written to {out}")


def parse_methods(text):
    if text == "all":
        return list(range(len(METHODS)))
    chosen = []
    for part in text.split(","):
        part = part.strip()
        m = int(part) if part.isdigit() else METHODS.index(part)
        if not 0 <= m < len(METHODS):
            raise ValueError(part)
        chosen.append(m)
    return sorted(set(chosen))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="72_video_qr_okuma_sonuclari.xlsx")
    parser.add_argument("--payloads", type=Path, required=True)
    parser.add_argument("--wechat-models", type=Path, help="Folder with detect_2026april.onnx and sr_2026april.onnx")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--localizer", choices=("detect", "full"), default="detect")
    parser.add_argument("--detect-edge", type=int, default=960, help="Long edge (px) for QR localization")
    parser.add_argument("--methods", default="all",
                        help="'all' or comma-separated indices/names in Table 1 order: " +
                             "; ".join(f"{i}={n}" for i, n in enumerate(METHODS)))
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Only the first N videos (smoke test)")
    parser.add_argument("--summarize", action="store_true", help="Only write summary.csv from finished videos")
    args = parser.parse_args()

    if args.summarize:
        summarize(args.output, args.limit or 72)
        return
    selected = parse_methods(args.methods)
    if WECHAT & set(selected) and args.wechat_models is None:
        parser.error("WeChat configurations need --wechat-models")
    if os.sched_getaffinity(0) != {args.cpu}:
        parser.error(f"Pin the process to CPU {args.cpu}, e.g. taskset -c {args.cpu} python ...")
    import torch
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs, payloads = experiment_jobs(args, only_light=None)
    if len(jobs) != 72 or sum(len(refs) for _, _, refs in jobs) != 360:
        raise ValueError("Expected the complete dataset of 72 videos and 360 print passes.")
    if args.limit:
        jobs = jobs[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    settings = json.dumps(manifest(args, jobs, selected), default=str, indent=2, ensure_ascii=False, sort_keys=True)
    metadata = args.output / "environment.json"
    keys = ("methods", "localizer", "detect_edge")
    if metadata.exists() and any(json.loads(metadata.read_text())[k] != json.loads(settings)[k] for k in keys):
        raise ValueError("The output folder holds a run with other settings; choose a new --output.")
    metadata.write_text(settings)
    model = load_model()
    pipelines = [Pipeline(m, model, args.wechat_models if m in WECHAT else None) for m in selected]
    localizer = Localizer(args.detect_edge)
    started = monotonic()
    for job in jobs:
        target = args.output / f"{job[0]:02d}.json.gz"
        if target.exists():
            continue
        record = measure_video(job, args, payloads, pipelines, selected, localizer)
        temp = target.with_suffix(".tmp")
        with gzip.open(temp, "wt", encoding="utf-8", compresslevel=3) as file:
            json.dump(record, file, ensure_ascii=False, separators=(",", ":"))
        temp.replace(target)
        print(f"{job[0] + 1:02d}/72 | {monotonic() - started:.0f} s | {job[1]}", flush=True)
    summarize(args.output, len(jobs))


if __name__ == "__main__":
    main()
