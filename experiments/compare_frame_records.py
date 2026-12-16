"""Compare the ROI-level frame records of two machines (e.g. Raspberry Pi vs. laptop).

Both inputs are outputs of benchmark_qr_matched_runs.py: a checkpoint folder or the
published zip (experiments/results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip).
For every video, print pass, frame and method, the new outcome must equal the outcome
of at least one reference repetition (the laptop itself is not fully deterministic:
one ROI of OpenCV + CLAHE + LIME differs between its repetitions). Compared:
stage (Raw/CLAHE/LIME/Retinex/None), correct read, wrong read, enhancement call and
the decoded bytes. Times are compared only as totals (CPU ratio per method).

Writes <output>/frame_mismatches.csv (every disagreeing ROI) and
<output>/machine_comparison.csv (counts and CPU per method), and prints a summary.
"""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import zipfile

from benchmark_qr_matched_runs import METHODS


DIM = "Loş"


class Source:
    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None

    def names(self):
        if self.zip:
            return self.zip.namelist()
        return [str(p.relative_to(self.path)) for p in self.path.rglob("*") if p.is_file()]

    def load(self, name):
        raw = self.zip.read(name) if self.zip else (self.path / name).read_bytes()
        return json.loads(gzip.decompress(raw))

    def repeats(self):
        found = sorted({n.split("/")[0] for n in self.names() if n.startswith("repeat-") and n.endswith(".json.gz")})
        return [r for r in found if sum(n.startswith(r + "/") and n.endswith(".json.gz") for n in self.names()) == 72]


def outcome(score):
    stage, hit, wrong, _clocks, attempted, symbols = score
    return stage, bool(hit), bool(wrong), bool(attempted), tuple(sorted((s[0], bool(s[2])) for s in symbols))


def totals(source, repeat):
    """Per method: total CPU (s), correct ROIs and passes, overall and in dim light."""
    stats = {g: [defaultdict(float) for _ in METHODS] for g in ("Tümü", DIM)}
    for video in range(72):
        data = source.load(f"{repeat}/{video:02d}.json.gz")
        for ref, rows in data["passes"]:
            groups = ("Tümü", DIM) if ref[1] == DIM else ("Tümü",)
            hit_pass = [False] * len(METHODS)
            for row in rows:
                for m, score in enumerate(row[1:]):
                    for g in groups:
                        stats[g][m]["cpu"] += score[3][0] / 1e9
                        stats[g][m]["roi"] += bool(score[1])
                    hit_pass[m] |= bool(score[1])
            for g in groups:
                for m in range(len(METHODS)):
                    stats[g][m]["passes"] += hit_pass[m]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", type=Path, required=True, help="Checkpoint folder (or zip) of the new machine")
    parser.add_argument("--reference", type=Path, required=True, help="Published laptop zip or checkpoint folder")
    parser.add_argument("--new-repeat", default="repeat-01")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    new, ref = Source(args.new), Source(args.reference)
    ref_repeats = ref.repeats()
    if not ref_repeats:
        raise SystemExit("No complete repetition in the reference.")
    args.output.mkdir(parents=True, exist_ok=True)
    mismatches = [0] * len(METHODS)        # new outcome seen in none of the reference repetitions
    unstable = [0] * len(METHODS)          # reference repetitions disagree among themselves
    compared = 0
    with (args.output / "frame_mismatches.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["video", "print", "lighting", "frame", "method", "reference outcomes", "new outcome"])
        for video in range(72):
            runs = [ref.load(f"{r}/{video:02d}.json.gz") for r in ref_repeats]
            b = new.load(f"{args.new_repeat}/{video:02d}.json.gz")
            a = runs[0]
            if a["video"] != b["video"] or len(a["passes"]) != len(b["passes"]):
                raise SystemExit(f"Video {video:02d}: the two runs do not cover the same passes.")
            for p, (ref_b, rows_b) in enumerate(b["passes"]):
                ref_a, rows_a = a["passes"][p]
                if ref_a != ref_b or [r[0] for r in rows_a] != [r[0] for r in rows_b]:
                    raise SystemExit(f"{a['video']} print {ref_a[3]}: different pass windows or frames.")
                for f, row_b in enumerate(rows_b):
                    for m, sb in enumerate(row_b[1:]):
                        compared += 1
                        seen = {outcome(run["passes"][p][1][f][1 + m]) for run in runs}
                        unstable[m] += len(seen) > 1
                        ob = outcome(sb)
                        if ob not in seen:
                            mismatches[m] += 1
                            writer.writerow([a["video"], ref_a[3], ref_a[1], row_b[0], METHODS[m],
                                             sorted(seen), ob])
    print(f"Reference repetitions: {', '.join(ref_repeats)}")
    print(f"Compared ROI outcomes: {compared:,} ({compared // len(METHODS):,} ROIs x {len(METHODS)} methods)")
    print(f"New outcomes seen in no reference repetition: {sum(mismatches)}")
    print(f"ROI outcomes that already vary between reference repetitions: {sum(unstable)}")

    new_stats = totals(new, args.new_repeat)
    ref_runs = [totals(ref, r) for r in ref_repeats]
    header = ["Işık", "Yöntem", "Farklı ROI çıktısı", "Referansta kendi içinde değişen ROI", "Doğru geçiş (referans)", "Doğru geçiş (yeni)",
              "Doğru ROI (referans)", "Doğru ROI (yeni)", "CPU referans ort. (s)", "CPU yeni (s)",
              "CPU oranı yeni/referans"]
    rows = []
    for g in ("Tümü", DIM):
        for m, name in enumerate(METHODS):
            ref_cpu = sum(run[g][m]["cpu"] for run in ref_runs) / len(ref_runs)
            rows.append([g, name, mismatches[m] if g == "Tümü" else "", unstable[m] if g == "Tümü" else "",
                         int(ref_runs[0][g][m]["passes"]), int(new_stats[g][m]["passes"]),
                         int(ref_runs[0][g][m]["roi"]), int(new_stats[g][m]["roi"]),
                         round(ref_cpu, 2), round(new_stats[g][m]["cpu"], 2),
                         round(new_stats[g][m]["cpu"] / ref_cpu, 2) if ref_cpu else None])
    with (args.output / "machine_comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Reference CPU = mean of {len(ref_runs)} laptop repetition(s)")
    for row in rows:
        print(" | ".join(str(v) for v in row))
    print(f"Written: {args.output / 'frame_mismatches.csv'}, {args.output / 'machine_comparison.csv'}")


if __name__ == "__main__":
    main()
