"""Measure exact brightness-gate optimizations in the ZXing → CLAHE → low-light LIME pipeline."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import json
import platform
import shlex
import sys

import cv2 as cv
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video
from compare_zxing_clahe_lime import CLAHE, DARK, NO_TIME, RAW
from compare_zxing_extra_low_light import group_metrics
from compare_zxing_retinex import LIGHTS
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness, scene_brightness
from qr_video_isik_tahmini_hizli import is_dark_gray, is_dark_scene
from qr_zxing_low_light_retries import lime_gray
from revision_qr_replay import DecoderComparators, add_time, serialize, timed
from revision_qr_report import describe


METHODS = ("Mevcut yüzdebirlik hesabı", "Histogramla loşluk", "Histogram ve gerektiğinde sahne kontrolü")


@dataclass
class FrameGate:
    index: int
    count: int
    scene_dark: bool
    scene_times: tuple
    needed: bool


def load_reference(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book["QR Bölgesi Kareleri"].values
        header = next(rows)
        fields = ("doğru", "yanlış", "LIME çağrısı", "çıktı (hex)")
        columns = [[header.index(f"{name} / {field}") for field in fields] for name in (RAW, CLAHE, DARK)]
        archive = defaultdict(dict)
        needed = set()
        for row in rows:
            video, order, frame = row[:3]
            print_history = archive[video, order]
            if frame in print_history:
                raise ValueError(f"Duplicate reference record: {(video, order, frame)}")
            scores = [(*[row[i] for i in c[:3]], json.loads(row[c[-1]])) for c in columns]
            print_history[frame] = (row[3], scores)
            if not scores[1][-1]:
                needed.add((video, frame))
        if sum(map(len, archive.values())) != 22801:
            raise ValueError("Expected 22,801 reference ROI records.")
        return archive, needed
    finally:
        book.close()


def compare_calls(reference, histogram, flip):
    if flip:
        alternative, alternative_time = timed(histogram)
        original, original_time = timed(reference)
    else:
        original, original_time = timed(reference)
        alternative, alternative_time = timed(histogram)
    if original != alternative:
        raise ValueError(f"Brightness classification differs: {(original, alternative)}")
    return original, (original_time, alternative_time)


def measure_job(job, args, payloads, archive, needed, decode, clahe):
    index, video, refs = job
    adjusted_refs = []
    for row in refs:
        ref = list(row)
        prior = archive[video, ref[3]]
        frames = [f for f, (_, scores) in prior.items() if scores[2][0]]
        ref[10], ref[11], ref[13] = len(frames), sum(v[1][2][1] for v in prior.values()), min(frames, default=None)
        adjusted_refs.append(tuple(ref))

    orders = iter(row[3] for row in refs)
    camera_frame = -1
    scene_checks = {}

    def frame_context(image, n):
        nonlocal camera_frame
        camera_frame += 1
        if not n:
            return None
        try:
            dark, duration = compare_calls(lambda: is_low_brightness(*scene_brightness(image)),
                                           lambda: is_dark_scene(image), camera_frame % 2)
        except ValueError as exc:
            raise ValueError(f"Scene mismatch in {video} frame {camera_frame}") from exc
        gate = FrameGate(camera_frame, n, dark, duration, (video, camera_frame) in needed)
        scene_checks[camera_frame] = gate
        return gate

    def measure(order, crop, half, expected, ctx):
        key = video, order, ctx.index
        prior_dark, previous = archive[video, order].pop(ctx.index)
        if prior_dark != ctx.scene_dark:
            raise ValueError(f"Scene differs from archived reference at {key}")
        expected_hex = expected.hex()
        raw, raw_time = timed(decode, crop)
        readings, clahe_time, lime_time = raw, NO_TIME, NO_TIME
        roi_times = (NO_TIME, NO_TIME)
        dark = False
        roi_checked = False
        if not raw:
            gray, gray_time = timed(cv.cvtColor, crop, cv.COLOR_BGR2GRAY)
            readings, elapsed = timed(lambda: decode(clahe.apply(gray)))
            clahe_time = add_time(gray_time, elapsed)
        first_two = serialize(readings, half, expected_hex, add_time(raw_time, clahe_time))
        if not readings and ctx.scene_dark:
            roi_checked = True
            try:
                dark, roi_times = compare_calls(lambda: is_low_brightness(*grayscale_brightness_metrics(gray)),
                                                 lambda: is_dark_gray(gray), (ctx.index + order) % 2)
            except ValueError as exc:
                raise ValueError(f"ROI mismatch at {key}") from exc
            if dark:
                readings, lime_time = timed(lambda: decode(lime_gray(crop, gray)[0]))

        def make_score(scene_cost, roi_cost):
            scene_cost_per_roi = tuple(t / ctx.count for t in scene_cost)
            times = add_time(raw_time, clahe_time, lime_time, scene_cost_per_roi, roi_cost)
            return serialize(readings, half, expected_hex, times, dark)

        regular = make_score(ctx.scene_times[0], roi_times[0])
        histogram = make_score(ctx.scene_times[1], roi_times[1])
        deferred = make_score(ctx.scene_times[1] if ctx.needed else NO_TIME, roi_times[1])
        current = (serialize(raw, half, expected_hex, raw_time), first_two, regular)
        if [(*r[:2], r[3], r[4]) for r in current] != previous:
            raise ValueError(f"Archived outcomes differ at {key}")
        return regular, histogram, deferred, (roi_checked, roi_times, bool(first_two[4]), lime_time)

    passages = measure_video((index, video, adjusted_refs), dataset=args.dataset, payloads=payloads,
                             make_readers=lambda: next(orders), measure_frame=measure, frame_context=frame_context)
    had_failed_roi = {r[0] for _, frames in passages for r in frames if not r[-1][2]}
    if had_failed_roi != {f for f, g in scene_checks.items() if g.needed}:
        raise ValueError(f"Unmatched lazy-scene schedule for {video}")
    for row in refs:
        if archive.pop((video, row[3])):
            raise ValueError(f"Unmatched ROI records for {video}, print {row[3]}")
    return passages, scene_checks


def write_workbook(path, args, passages, scenes):
    book = Workbook()
    summary = book.active
    summary.title = "Akış Karşılaştırması"
    summary.append(["Işık", "Yöntem", "Doğru baskı", "Tüm baskı", "Doğru kare", "Tüm ROI", "Yanlış QR içeriği",
                    "LIME çağrısı", "ROI CPU toplamı (sn)", "ROI duvar toplamı (sn)",
                    "Kamera karesi medyan duvar (ms)", "Kamera karesi P95 duvar (ms)"])
    stages = book.create_sheet("Loşluk Aşamaları")
    stages.append(["Işık", "Yöntem", "Sahne kontrol sayısı", "ROI kontrol sayısı", "Sahne CPU (sn)",
                   "ROI kontrol CPU (sn)", "Toplam loşluk CPU (sn)", "Sahne P95 CPU (ms)",
                   "ROI kontrolü P95 CPU (ms)"])
    detail = book.create_sheet("QR Bölgesi Kareleri")
    detail.append(["Video", "Işık", "Baskı sırası", "Kare", "ROI kontrol edildi", "LIME çağrıldı", "Doğru", "Yanlış",
                   "Ham QR baytları (hex)", "Referans ROI kontrol CPU (ms)", "Histogram ROI kontrol CPU (ms)",
                   "LIME CPU (ms)", *[f"{m} / toplam CPU (ms)" for m in METHODS]])
    scene_sheet = book.create_sheet("Sahne Kareleri")
    scene_sheet.append(["Video", "Işık", "Kare", "Tam görünür ROI sayısı", "Sahne loş",
                        "En az bir başarısız ROI", "Referans sahne CPU (ms)", "Histogram sahne CPU (ms)"])

    lights = {ref[5]: ref[1] for ref, _ in passages}
    for light in LIGHTS:
        scope = [p for p in passages if light == "Tümü" or p[0][1] == light]
        frame_gates = [g for video, gates in scenes.items() if light in ("Tümü", lights[video]) for g in gates.values()]
        roi_gates = [r[-1][1] for _, rows in scope for r in rows if r[-1][0]]
        for j, name in enumerate(METHODS):
            out = group_metrics(scope, j)
            summary_row = [light, name, out[1], out[0], out[3], out[2], out[4], out[5], out[8], out[9],
                           out[23], out[25]]
            summary.append(summary_row)
            col = min(j, 1)
            scene_ticks = [g.scene_times[col][0] for g in frame_gates if j < 2 or g.needed]
            roi_ticks = [times[col][0] for times in roi_gates]
            scene_sec = sum(scene_ticks) / 1e9
            roi_sec = sum(roi_ticks) / 1e9
            stats = [light, name, len(scene_ticks), len(roi_ticks), scene_sec, roi_sec, scene_sec + roi_sec,
                     describe(scene_ticks, 1e6)[2], describe(roi_ticks, 1e6)[2]]
            stages.append(stats)
            if light in ("Tümü", "Loş"):
                print(summary_row, stats[2:7], flush=True)
    for ref, series in passages:
        for frame, _, *scores, diagnostic in series:
            checked, durations, _, lime_time = diagnostic
            correct, wrong, _, used, symbols = scores[0]
            if any((r[0], r[1], r[3], r[4]) != (correct, wrong, used, symbols) for r in scores):
                raise ValueError("Optimizations changed decoded outcomes.")
            detail.append([ref[5], ref[1], ref[3], frame, checked, used, correct, wrong, json.dumps(symbols),
                           durations[0][0] / 1e6, durations[1][0] / 1e6, lime_time[0] / 1e6,
                           *[s[2][0] / 1e6 for s in scores]])
    for name, frames in scenes.items():
        for index, gate in frames.items():
            scene_sheet.append([name, lights[name], index, gate.count, gate.scene_dark, gate.needed,
                                *[q[0] / 1e6 for q in gate.scene_times]])

    notes = book.create_sheet("Yöntem")
    for row in (
        ("Alan", "Açıklama"),
        ("Kapsam", "72 video, 360 baskı geçişi, 22.801 tam görünür bölge. Bütün ham QR baytları ve LIME çağrıları önceki ZXing → CLAHE → loşta LIME deneyiyle karşılaştırıldı."),
        ("Histogram", "8 bit gri görüntünün 256 kutulu histogramı. Medyan ve P90 için referansla aynı komşu sıra istatistikleri ve doğrusal enterpolasyon kullanıldı. Medyan ≤80, P90 ≤135 ve 160/480 px aynı."),
        ("Gerektiğinde sahne", "Sahne kararı, en az bir ROI'nin ZXing ve CLAHE okumaları boş kaldığı karelerde gerekir. Durum yeniden çözülen baytlarla doğrulandı. Aynı karedeki başarısız bölgeler tek sahne kararını paylaşır."),
        ("Eşleştirme", "Sahneye ve kontrol gerektiren ROI'lere geleneksel ve histogramlı hesap uygulandı. Kararlar bire bir eşleşince tek LIME sonucu paylaşıldı."),
        ("Süre", "Tek mantıksal işlemcide yeni aşama ölçümleri. İki loşluk hesabı sıraları dönüşümlü denenir. Kullanılan aşamaların süreleri toplanır. Gecikmeli kolun maliyeti, geçerli karelerde ölçülen histogram süreleri kullanılarak oluşturuldu."),
        ("Sınırlar", "Video okuma, kırpma ve Excel kaydı hariç. Kamera karesi süreleri, aynı karedeki ROI sürelerinin toplamıdır. Raspberry Pi veya Jetson ölçümü yapılmadı."),
        ("Ortam", f"{platform.machine()} | Python {platform.python_version()} | OpenCV {cv.__version__} | NumPy {np.__version__}"),
        ("Komut", shlex.join([sys.executable, *sys.argv])),
        ("Referans", str(args.results_reference)),
    ):
        notes.append(row)
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 42
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.column_dimensions[get_column_letter(cell.column)].width = 21
    for sheet in (summary, stages):
        sheet.column_dimensions["B"].width = 44
    for sheet in (detail, scene_sheet):
        sheet.column_dimensions["A"].width = 47
    notes.column_dimensions["B"].width = 117
    for row in notes.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[row[0].row].height = 42
    for sheet, first in ((summary, 9), (stages, 5)):
        for row in sheet.iter_rows(min_row=2, min_col=first):
            for cell in row:
                cell.number_format = "0.000"
    temp = path.with_suffix(".tmp.xlsx")
    book.save(temp)
    book.close()
    reopened = load_workbook(temp, read_only=True)
    try:
        assert reopened[detail.title].max_row == 22802
        assert reopened[scene_sheet.title].max_row == 15112
    finally:
        reopened.close()
    temp.replace(path)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--results-reference", type=Path, required=True)
    parser.set_defaults(workers=1)
    args = parser.parse_args()
    if args.output.exists() or args.workers != 1:
        parser.error("Use one worker and a new output file.")

    cv.setNumThreads(1)
    args.skip_zxing, args.wechat_models = False, None
    decode = DecoderComparators(args).read_zxing
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    archive, needed = load_reference(args.results_reference)
    jobs, payloads = experiment_jobs(args, only_light=None)
    all_passages, all_scenes = [], {}
    for n, job in enumerate(jobs, start=1):
        passages, scenes = measure_job(job, args, payloads, archive, needed, decode, clahe)
        all_passages.extend(passages)
        all_scenes[job[1]] = scenes
        if n % 8 == 0:
            print(f"{n}/{len(jobs)} video", flush=True)
    if archive or len(jobs) != 72 or len(all_passages) != 360:
        raise ValueError("Missing reference videos or passages.")
    write_workbook(args.output, args, all_passages, all_scenes)


if __name__ == "__main__":
    main()
