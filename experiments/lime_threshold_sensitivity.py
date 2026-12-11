"""Reproduce AdaptLIME-QR's five threshold settings from recorded ROI data.

The scene and ROI brightness metrics come from the 72 original video records.
Six ROI metrics that were missing there were recomputed from the source videos
using the original annotations and crop rule, and are supplied as a small CSV.
The workbook supplies the measured decoding outcomes for the CLAHE and LIME
branches. This replay reports gate activations and correctness, without timing.
"""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

from openpyxl import load_workbook


RESULTS = Path(__file__).resolve().parent / "results"
RECORDS = RESULTS / "major_revision_72_videos"
SETTINGS = ((60, 135), (80, 115), (80, 135), (80, 155), (100, 135))
REFERENCE = (80, 135)
CLAHE = "ZXing-C++ + CLAHE"
UNCONDITIONAL = "ZXing-C++ → CLAHE → her ışıkta LIME"
ADAPTIVE = "ZXing-C++ → CLAHE → loşta LIME"


def load_brightness():
    brightness = {}
    dim_passes = set()
    all_passes = set()
    videos = set()
    files = sorted((RECORDS / "video_records").glob("*.json.gz"))
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            record = json.load(stream)
        video = record["video"]
        videos.add(video)
        for passage in record["passages"]:
            key = video, passage["print_order"]
            all_passes.add(key)
            if passage["light"] == "Loş":
                dim_passes.add(key)
            for frame in passage["frames"]:
                frame_key = (*key, frame["frame"])
                if frame_key in brightness:
                    raise ValueError(f"Duplicate brightness record: {frame_key}")
                roi = frame["roi_metrics"].get("480")
                brightness[frame_key] = (frame["scene"]["160"][0], None if roi is None else roi[0])
    if (len(files), len(videos), len(all_passes), len(dim_passes), len(brightness)) != (72, 72, 360, 120, 22801):
        raise ValueError("Incomplete coverage in the brightness records.")
    return brightness, dim_passes


def sweep():
    brightness, dim_passes = load_brightness()
    with (RECORDS / "lime_threshold_uncached_roi_brightness.csv").open(newline="", encoding="utf-8") as stream:
        extra_roi = {(r["video"], int(r["print_order"]), int(r["frame"])):
                     (float(r["roi_median"]), float(r["roi_p90"])) for r in csv.DictReader(stream)}
    used_extra = set()
    seen = set()
    triggers, correct = defaultdict(set), defaultdict(set)
    book = load_workbook(RESULTS / "72_video_zxing_clahe_lime_karsilastirmasi.xlsx", read_only=True, data_only=True)
    try:
        rows = book["QR Bölgesi Kareleri"].values
        header = next(rows)
        fields = ((CLAHE, "doğru"), (UNCONDITIONAL, "doğru"), (UNCONDITIONAL, "LIME çağrısı"),
                  (ADAPTIVE, "doğru"), (ADAPTIVE, "LIME çağrısı"))
        columns = [header.index(f"{method} / {field}") for method, field in fields]
        for row in rows:
            key = row[:3]
            if key in seen:
                raise ValueError(f"Duplicate decoding record: {key}")
            seen.add(key)
            scene, roi = brightness[key]
            clahe_ok, lime_ok, eligible, expected, expected_gate = (row[i] for i in columns)
            if eligible and roi is None and any(scene[0] <= m and scene[1] <= p for m, p in SETTINGS):
                roi = extra_roi[key]
                used_extra.add(key)
            for m, p in SETTINGS:
                gate = eligible and scene[0] <= m and scene[1] <= p and roi is not None and roi[0] <= m and roi[1] <= p
                hit = lime_ok if gate else clahe_ok
                if (m, p) == REFERENCE and (gate, hit) != (expected_gate, expected):
                    raise ValueError(f"The reference decision differs for {key}")
                if gate:
                    triggers[m, p].add(key)
                if hit:
                    correct[m, p].add(key)
    finally:
        book.close()
    if seen != brightness.keys() or used_extra != extra_roi.keys() or len(used_extra) != 6:
        raise ValueError("Brightness and decoding records do not cover the same frames.")
    if (len(correct[REFERENCE]), len(triggers[REFERENCE])) != (9175, 5696):
        raise ValueError("The reference totals differ from the archived experiment.")

    results = []
    for m, p in SETTINGS:
        all_hits = correct[m, p]
        dim_hits = {key for key in all_hits if key[:2] in dim_passes}
        total = len(triggers[m, p]), len({key[:2] for key in all_hits}), len(all_hits)
        dim = (sum(key[:2] in dim_passes for key in triggers[m, p]),
               len({key[:2] for key in dim_hits}), len(dim_hits))
        results.append((m, p, total, dim))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Write the article's five-row sensitivity table to this new file.")
    args = parser.parse_args()
    results = sweep()
    for label, dim in (("Tümü", False), ("Loş", True)):
        for m, p, total, low_light in results:
            print(label, m, p, *(low_light if dim else total))

    if args.csv is not None:
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["median_cutoff", "p90_cutoff", "lime_calls", "correct_passes", "correct_rois",
                             "dim_correct_passes", "dim_correct_rois"])
            writer.writerows([m, p, *total, *dim[1:]] for m, p, total, dim in results)


if __name__ == "__main__":
    main()
