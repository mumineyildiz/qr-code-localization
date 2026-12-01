"""Replay the previous annotated low-light QR experiment and write a paired XLSX.

Pass the previous experiment cache (--dataset). It contains files.json, videos/XX.mp4,
identified/XX.json (reference quads), and prepared/XX.npz (frame-to-reference transforms).
--payloads maps two-digit QR identifiers to independently verified hexadecimal payloads.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
from time import thread_time

import cv2 as cv
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_kod_asil_okuma_v2_chen import ChenReader
from qr_pyzbar_region_retry import RegionDetector
from qr_video_common import DecodeTimer


FPS = 30
SHADOW_SPREAD = 20
METHODS = ("Pyzbar V2", "Pyzbar V2 + Chen")
PATCH_CORNERS = np.array([[0, 0], [63, 0], [63, 63], [0, 63]], dtype=np.float32)


def measure_readings(reader, image, half, **read_options):
    timer = DecodeTimer()
    start = thread_time()
    readings = reader.read(image, timer, **read_options)
    elapsed = (thread_time() - start) * 1000
    plausible = [r for r in readings if r.quad is None or np.linalg.norm(r.quad.mean(axis=0) - half) <= half * 0.60]
    return plausible, elapsed


def measure_reader(reader, image, half, payload, **read_options):
    plausible, elapsed = measure_readings(reader, image, half, **read_options)
    return (
        any(r.payload == payload for r in plausible),
        any(r.payload != payload for r in plausible),
        elapsed,
        any(r.payload == payload and r.method == getattr(reader, "retry_method", None) for r in plausible),
    )


def illumination_spread(gray, quad):
    """Estimate within-code brightness differences using tile upper percentiles."""
    transform = cv.getPerspectiveTransform(quad, PATCH_CORNERS)
    patch = cv.warpPerspective(gray, transform, (64, 64))[4:-4, 4:-4]
    tiles = patch.reshape(4, 14, 4, 14).transpose(0, 2, 1, 3).reshape(16, -1)
    return float(np.ptp(np.percentile(tiles, 90, axis=1)))


def make_chen_readers():
    baseline = PyzbarReader()
    baseline.detector = RegionDetector(baseline.detector)
    return baseline, ChenReader()


def measure_chen_frame(readers, crop, half, payload):
    baseline, chen = readers
    before = chen.failed_patches, chen.block_decodes
    base = measure_reader(baseline, crop, half, payload)
    new = measure_reader(chen, crop, half, payload)
    return base, new, chen.failed_patches - before[0], chen.block_decodes - before[1]


def measure_video(job, *, dataset, payloads, make_readers=make_chen_readers, measure_frame=measure_chen_frame,
                  frame_context=None, preserve_baseline=True):
    index, name, references = job
    cv.setNumThreads(1)
    stem = f"{index:02d}"
    payload = bytes.fromhex(payloads[name.split("_")[2]])
    reference_boxes = json.loads((dataset / "identified" / f"{stem}.json").read_text())["boxes"]
    with np.load(dataset / "prepared" / f"{stem}.npz") as annotations:
        width, height = int(annotations["width"]), int(annotations["height"])
        transforms = np.linalg.inv(annotations["t"])
    boxes = np.array([
        [cv.perspectiveTransform(np.array([box], dtype=np.float32), matrix)[0] for matrix in transforms]
        for box in reference_boxes
    ])
    visible = (boxes >= 0).all(axis=(2, 3)) & (boxes < [width, height]).all(axis=(2, 3))
    windows = [np.flatnonzero(mask) for mask in visible]
    assert len(windows) == len(references) == 5, name
    for window, ref in zip(windows, references):
        assert len(window) and (window[0], window[-1], len(window)) == ref[6:9], (name, ref[3])
    centers = np.rint(boxes.mean(axis=2)).astype(int)
    half_sides = [int(np.ceil(np.ptp(boxes[j, win], axis=1).max() * .64)) for j, win in enumerate(windows)]
    readers = [make_readers() for _ in windows]
    frames = [[] for _ in windows]
    capture = cv.VideoCapture(str(dataset / "videos" / f"{stem}.mp4"))
    frame_index = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open {name}")
        while (ret := capture.read())[0]:
            if frame_index >= len(transforms):
                raise ValueError(f"Unexpected extra frames in {name}")
            image = ret[1]
            active = np.flatnonzero(visible[:, frame_index])
            if frame_context is not None:
                context = frame_context(image, len(active))
            elif len(active):
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            for j in active:
                half = half_sides[j]
                x, y = centers[j, frame_index]
                left, right, top, bottom = x - half, x + half, y - half, y + half
                crop = image[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
                crop = cv.copyMakeBorder(crop, max(-top, 0), max(bottom - height, 0),
                                         max(-left, 0), max(right - width, 0),
                                         cv.BORDER_CONSTANT, value=(255, 255, 255))
                if frame_context is None:
                    context = illumination_spread(gray, boxes[j, frame_index])
                    scores = measure_frame(readers[j], crop, half, payload)
                else:
                    scores = measure_frame(readers[j], crop, half, payload, context)
                if preserve_baseline and scores[0][0] and not scores[1][0]:
                    raise AssertionError((name, int(j), frame_index, "V2 match disappeared"))
                frames[j].append((frame_index, context, *scores))
            frame_index += 1
    finally:
        capture.release()
    assert frame_index == len(transforms), (name, frame_index, len(transforms))
    for series, ref in zip(frames, references):
        hits = [f for f, _, base, *_ in series if base[0]]
        assert (len(hits), sum(row[2][1] for row in series), next(iter(hits), None)) == (ref[10], ref[11], ref[13]), (name, ref[3])
    return [(ref[:9], series) for ref, series in zip(references, frames)]


def median(values):
    return float(np.median(values)) if len(values) else None


def score(passage, i):
    ref, frames = passage
    hits = [row[0] for row in frames if row[i + 2][0]]
    first = next(iter(hits), None)
    latency = (first - ref[6]) * 1000 / FPS if first is not None else None
    wrong = sum(row[i + 2][1] for row in frames)
    return first, latency, len(hits), wrong


def summarize(passages, i, method_names=METHODS):
    scores = [score(p, i) for p in passages]
    frames = [row for _, series in passages for row in series]
    latencies = [result[1] for result in scores if result[1] is not None]
    successes, correct = len(latencies), sum(result[2] for result in scores)
    return [method_names[i], len(passages), successes, len(passages) - successes, successes / len(passages),
            len(frames), correct, correct / len(frames), sum(result[3] for result in scores),
            median(latencies), median([row[i + 2][2] for row in frames]),
            float(np.percentile([row[i + 2][2] for row in frames], 95))]


def write_workbook(path, passages):
    wb = Workbook()
    overall = wb.active
    overall.title = "Genel"
    summary_headers = ["Yöntem", "Geçiş", "Okundu", "Okunamadı", "Geçiş başarısı", "Baskı-kare",
                       "Doğru baskı-kare", "Doğru kare oranı", "Yanlış içerikli kare",
                       "Medyan ilk okuma (ms)", "Medyan ROI CPU (ms)", "p95 ROI CPU (ms)"]
    overall.append(summary_headers)
    for i in range(2):
        values = summarize(passages, i)
        overall.append(values)
        print(values, flush=True)

    subgroups = wb.create_sheet("Baskı ve Açı")
    subgroups.append(["Gruplama", "Koşul", *summary_headers])
    for label, index in (("Açı (°)", 2), ("Baskı", 4)):
        groups = defaultdict(list)
        for p in passages:
            groups[p[0][index]].append(p)
        for key, group in groups.items():
            for i in range(2):
                subgroups.append([label, key, *summarize(group, i)])

    detail = wb.create_sheet("Geçişler")
    detail.append(["QR kimliği", "Işık", "Açı (°)", "Baskı sırası", "Baskı koşulu", "Video",
                   "İlk tam görünür kare", "Son tam görünür kare", "Baskı-kare", "Yüksek fark taşıyan kare",
                   "V2 sonucu", "Chen sonucu", "V2 ilk doğru kare", "Chen ilk doğru kare",
                   "V2 ilk okuma (ms)", "Chen ilk okuma (ms)", "Chen − V2 süre (ms)", "V2 doğru kare",
                   "Chen doğru kare", "V2 yanlış içerikli kare", "Chen yanlış içerikli kare",
                   "Chen ile ek doğru kare", "Chen için incelenen yama", "Chen blok çözme denemesi"])
    per_frame = wb.create_sheet("Baskı Kareleri")
    per_frame.append(["Video", "Baskı sırası", "Kare", "Parlaklık farkı", "Yüksek parlaklık farkı",
                      "V2 doğru", "Chen doğru", "V2 yanlış içerik", "Chen yanlış içerik", "V2 ROI CPU (ms)",
                      "Chen ROI CPU (ms)", "Chen ile doğru", "İncelenen yama", "Blok çözme denemesi"])
    gained = earlier = same = 0
    paired = []
    for p in passages:
        ref, frames = p
        base, new = score(p, 0), score(p, 1)
        gained += base[0] is None and new[0] is not None
        delta = new[1] - base[1] if base[1] is not None else None
        if delta is not None:
            paired.append(delta)
            earlier += delta < 0
            same += delta == 0
        detail.append([*ref, sum(row[1] >= SHADOW_SPREAD for row in frames),
                       "Okundu" if base[0] is not None else "Okunamadı", "Okundu" if new[0] is not None else "Okunamadı",
                       base[0], new[0], base[1], new[1], delta, base[2], new[2], base[3], new[3],
                       new[2] - base[2], sum(row[4] for row in frames), sum(row[5] for row in frames)])
        for frame, spread, base_frame, new_frame, patches, decodes in frames:
            per_frame.append([ref[5], ref[3], frame, spread, spread >= SHADOW_SPREAD,
                              base_frame[0], new_frame[0], base_frame[1], new_frame[1],
                              base_frame[2], new_frame[2], new_frame[3], patches, decodes])

    effects = wb.create_sheet("Eşleştirilmiş Fark")
    effects.append(["Ek okunan geçiş", "Ortak okunan geçiş", "Daha erken ilk okuma", "Aynı ilk okuma",
                    "Daha geç ilk okuma", "Medyan ilk okuma farkı (ms)"])
    effects.append([gained, len(paired), earlier, same, len(paired) - earlier - same, median(paired)])
    print("Paired", gained, len(paired), earlier, same, median(paired), flush=True)

    light = wb.create_sheet("Parlaklık Farkı")
    light.append(["Parlaklık farkı", "Baskı-kare", "V2 doğru kare", "Chen doğru kare", "Ek doğru kare",
                  "Chen için incelenen yama", "Chen blok çözme denemesi"])
    all_frames = [row for _, frames in passages for row in frames]
    for label, frames in [("Tümü", all_frames), ("Yüksek (≥20)", [r for r in all_frames if r[1] >= SHADOW_SPREAD]),
                          ("Düşük (<20)", [r for r in all_frames if r[1] < SHADOW_SPREAD])]:
        base, new = sum(r[2][0] for r in frames), sum(r[3][0] for r in frames)
        values = [label, len(frames), base, new, new - base, sum(r[4] for r in frames), sum(r[5] for r in frames)]
        light.append(values)
        print(values, flush=True)

    notes = wb.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    for row in [
        ("Veri", "24 loş video. İki yöntem aynı tam görünür baskı-karelerde, aynı önceki ROI ve bağımsız beklenen QR baytlarıyla sınandı. Önceki 120 referans geçişin V2 okuma sayıları ve ilk doğru kareleri doğrulandı."),
        ("Chen uyarlaması", "Chen vd. (2019), Bölüm 3, doi:10.3390/s19245466. Perspektifi düzeltilmiş yamada siyah şapka dönüşümü, iki eksende 1:1:3:1:1 deseninden blok boyutu, ilk blokta iteratif eşik ve diğer bloklarda ayrı Otsu. 31×31 yerel istatistik penceresi, köşe taraması ve desen aramasında Otsu yedeği bu uygulamanın seçimleridir."),
        ("Yeniden deneme", "Chen, V2 gri yama ve Gauss adaptif eşikleme sonucu boş olduğunda aynı geometriyle denenir. Desen bulunamazsa blok çözücüsü çağrılmaz. Işık etiketi ve parlaklık farkı okuyucuya verilmez."),
        ("Parlaklık farkı", "Bağımsız referans QR bölgesi 64×64 piksele doğrultuldu, kenarlardan 4 piksel atıldı. 4×4 blokta 90. yüzdelik gri seviyelerin en büyüğü ve en küçüğü arasındaki fark alındı. ≥20 gri seviye farkı keşifsel eşiktir. Baskı hasarı ve yansıma da ölçümü etkileyebilir."),
        ("İlk okuma süresi", "İlk tam görünür kareden ilk doğru kareye kadar geçen video süresi, 30 FPS. ROI CPU süresi ayrıdır ve video girişi ile ROI çıkarımını kapsamaz."),
        ("Analiz birimi", "Bir baskı geçişi en az bir karede doğru içerik okunursa başarılıdır. Aynı videodaki baskı ve kare sonuçları bağımlı olduğundan tablolar betimseldir."),
    ]:
        notes.append(row)

    for ws in wb:
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        ws.row_dimensions[1].height = 32
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(cell.column)].width = 22
    for ws, columns in [(overall, (5, 8)), (subgroups, (7, 10))]:
        for column in columns:
            for cells in ws.iter_rows(min_row=2, min_col=column, max_col=column):
                cells[0].number_format = "0.00%"
    for ws, columns in [(overall, (10, 11, 12)), (subgroups, (12, 13, 14)),
                        (detail, (15, 16, 17)), (per_frame, (4, 10, 11)), (effects, (6,))]:
        for column in columns:
            for cells in ws.iter_rows(min_row=2, min_col=column, max_col=column):
                cells[0].number_format = "0.00"
    detail.column_dimensions["F"].width = 42
    per_frame.column_dimensions["A"].width = 42
    notes.column_dimensions["B"].width = 110
    for cell in list(notes["B"])[1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[cell.row].height = 54
    temporary = path.with_suffix(".tmp.xlsx")
    wb.save(temporary)
    with temporary.open("rb") as stream:
        check = load_workbook(stream, read_only=True)
        assert check["Geçişler"].max_row == len(passages) + 1
        assert check["Baskı Kareleri"].max_row == len(all_frames) + 1
        check.close()
    temporary.replace(path)


def experiment_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for arg in ("dataset", "payloads", "reference", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    return parser


def experiment_jobs(args, only_light="Loş"):
    names = json.loads((args.dataset / "files.json").read_text())
    payloads = json.loads(args.payloads.read_text())
    wb = load_workbook(args.reference, read_only=True, data_only=True)
    by_video = defaultdict(list)
    for ref in wb["360 Baskı Sonucu"].iter_rows(min_row=2, values_only=True):
        if only_light is None or ref[1] == only_light:
            by_video[ref[5]].append(ref)
    wb.close()
    jobs = [(i, name, sorted(by_video[name], key=lambda row: row[3]))
            for i, name in enumerate(names) if name in by_video]
    assert len(jobs) == len(by_video)
    return jobs, payloads


def run_experiment(args, *, make_readers=make_chen_readers, measure_frame=measure_chen_frame, initializer=None):
    jobs, payloads = experiment_jobs(args)
    assert len(jobs) == 24
    measure = partial(measure_video, dataset=args.dataset, payloads=payloads,
                      make_readers=make_readers, measure_frame=measure_frame)
    passages = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initializer) as pool:
        for job, result in zip(jobs, pool.map(measure, jobs)):
            print(f"{job[1]}: verified {len(result)} passages", flush=True)
            passages.extend(result)
    assert len(passages) == 120 and sum(len(series) for _, series in passages) == 6531
    return passages


def main():
    parser = experiment_parser(__doc__)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output already exists")
    write_workbook(args.output, run_experiment(args))


if __name__ == "__main__":
    main()
