"""Print-degradation breakdown and read-continuity analysis from stored frame records.

Reproduces, from the published laptop frame records (no new experiment):
  * passes_by_condition.csv      correct passes of the 13 configurations per print condition (Fig. 4a)
  * passes_by_condition_light.csv  condition x illumination for ZXing-C++, AdaptLIME-QR and
                                 WeChatQRCode + CLAHE + LIME (Fig. 4b, c)
  * continuity_metrics.csv       read rate, reads per decoded pass, longest run of consecutive
                                 correct frames and first-to-last interval (Table 5)
  * continuity_paired_tests.csv  paired differences on the dim passes with 95% bootstrap CIs
                                 that resample whole videos (20,000 resamples, seed 1)

Usage:
  python experiments/analysis_degradation_continuity.py \
    --main experiments/results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip \
    --ablation ABLATION_FRAME_RECORDS.zip --output OUT_DIR
"""

import argparse
import csv
import gzip
import json
from math import comb
from pathlib import Path
import zipfile

import numpy as np

CONDITIONS = ["Temiz", "Yüzey izi / kırışıklık", "Merkezi örtülme", "Belirgin leke", "Yerel bozulma"]
CONDITION_EN = ["Clean", "Mark / crease", "Central occlusion", "Pronounced stain", "Local damage"]
LIGHTS = ["Aydınlık", "Parlak ışık", "Loş"]
LIGHT_EN = ["Daylight", "Flash", "Dim"]
DIM = "Loş"


def load(path, repeat="repeat-01"):
    """Methods and one record per pass: lighting, condition, video, frames, hits[frame, method]."""
    archive = zipfile.ZipFile(path)
    methods = json.loads(archive.read("environment.json"))["methods"]
    passes = []
    for video in range(72):
        data = json.loads(gzip.decompress(archive.read(f"{repeat}/{video:02d}.json.gz")))
        for ref, rows in data["passes"]:
            passes.append(dict(light=ref[1], condition=ref[4], video=video,
                               frames=np.array([r[0] for r in rows]),
                               hits=np.array([[bool(s[1]) for s in r[1:]] for r in rows])))
    return methods, passes


def longest_run(hits):
    best = current = 0
    for hit in hits:
        current = current + 1 if hit else 0
        best = max(best, current)
    return best


def continuity(record, m):
    hits = record["hits"][:, m]
    idx = np.flatnonzero(hits)
    if not len(idx):
        return None
    return len(idx), longest_run(hits), (idx[-1] - idx[0]) * 1000 / 30


def write(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print("written", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    methods, passes = load(args.main)
    rows = [[name] + [sum(p["hits"][:, m].any() for p in passes if p["condition"] == c) for c in CONDITIONS]
            for m, name in enumerate(methods)]
    write(args.output / "passes_by_condition.csv", ["configuration"] + CONDITION_EN, rows)
    rows = []
    for name in ("ZXing-C++", "AdaptLIME-QR", "WeChatQRCode + CLAHE + LIME"):
        m = methods.index(name)
        for c, c_en in zip(CONDITIONS, CONDITION_EN):
            rows.append([name, c_en] + [sum(p["hits"][:, m].any() for p in passes
                                             if p["condition"] == c and p["light"] == l) for l in LIGHTS])
    write(args.output / "passes_by_condition_light.csv", ["configuration", "condition"] + LIGHT_EN, rows)

    methods, passes = load(args.ablation)
    rows = []
    for group, keep in (("All", lambda p: True), ("Dim", lambda p: p["light"] == DIM)):
        chosen = [p for p in passes if keep(p)]
        for m, name in enumerate(methods):
            rate = [p["hits"][:, m].mean() for p in chosen]
            stats = [s for s in (continuity(p, m) for p in chosen) if s]
            reads, runs, spans = (np.array(x) for x in zip(*stats))
            rows.append([group, name, len(stats), round(100 * np.mean(rate), 2), np.median(reads),
                         np.median(runs), round(float(np.median(spans)), 1)])
    write(args.output / "continuity_metrics.csv",
          ["series", "configuration", "decoded passes", "read rate (%)", "reads per decoded pass (median)",
           "longest run, frames (median)", "first-to-last interval, ms (median)"], rows)

    rng = np.random.default_rng(1)
    target = methods.index("AdaptLIME-QR")
    rows = []
    dim = [p for p in passes if p["light"] == DIM]
    for other in ("ZXing-C++", "ZXing-C++ + CLAHE", "ZXing-C++ + LIME in dim"):
        o = methods.index(other)
        diffs = []
        for p in dim:
            a, b = continuity(p, target), continuity(p, o)
            if a and b:
                diffs.append([p["video"], *(np.array(a) - np.array(b))])
        diffs = np.array(diffs)
        videos = np.unique(diffs[:, 0])
        sums = np.array([diffs[diffs[:, 0] == v, 1:].sum(0) for v in videos])
        counts = np.array([(diffs[:, 0] == v).sum() for v in videos])
        draw = rng.integers(0, len(videos), (20000, len(videos)))
        means = sums[draw].sum(1) / counts[draw].sum(1)[:, None]
        for k, metric in enumerate(("reads per pass", "longest run (frames)", "first-to-last (ms)")):
            x = diffs[:, 1 + k]
            low, high = np.percentile(means[:, k], [2.5, 97.5])
            up, down = int((x > 0).sum()), int((x < 0).sum())
            n = up + down
            p_sign = min(1.0, 2 * sum(comb(n, j) for j in range(min(up, down) + 1)) / 2 ** n) if n else 1.0
            rows.append([f"AdaptLIME-QR - {other}", metric, len(x), len(videos), round(x.mean(), 2),
                         round(low, 2), round(high, 2), up, down, round(p_sign, 5)])
    write(args.output / "continuity_paired_tests.csv",
          ["comparison", "metric", "passes", "videos", "mean difference", "95% CI low", "95% CI high",
           "passes increased", "passes decreased", "sign test p"], rows)


if __name__ == "__main__":
    main()
