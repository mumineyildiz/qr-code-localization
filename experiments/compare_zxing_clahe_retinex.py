"""Evaluate CLAHE and low-light Retinex as successive ZXing-C++ retries."""

from collections import defaultdict
import gzip
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import torch

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video
from compare_rotation import paired
from compare_zxing_retinex import LIGHTS, passage_outcome, read_retinex_retry
from qr_retinex_unet import load_model
from qr_video_isik_tahmini import is_low_brightness, scene_brightness
from revision_qr_replay import DecoderComparators, add_time, serialize, timed
from revision_qr_report import BENCHMARK, describe


METHODS = ("ZXing-C++", "ZXing-C++ + CLAHE", "ZXing-C++ + adaptif Retinex",
           "ZXing-C++ → CLAHE → loşta Retinex")
REST = ("Pyzbar V2", "V2 + CLAHE", "V2 + adaptif Retinex",
        "Önerilen V2 → CLAHE → loşta Retinex", "OpenCV V2", "WeChatQRCode")
HEADER = ["Işık", "Yöntem", "Baskı geçişi", "Doğru geçiş", "Kare", "Doğru kare", "Yanlış içerikli kare",
          "CLAHE denemesi", "Retinex denemesi", "Medyan ilk doğru okuma (video ms)",
          "Toplam CPU (s)", "Toplam duvar (s)",
          *[f"ROI {clock} {metric} (ms)" for clock in ("CPU", "duvar") for metric in ("ortalama", "medyan", "P90", "P95")]]


def measure_video_methods(job, args, payloads, decode, clahe, model, old_adaptive):
    index, name, references = job
    with gzip.open(args.revision / "video_records" / f"{index:02d}.json.gz", "rt", encoding="utf-8") as handle:
        previous = json.load(handle)
    assert previous["video"] == name
    history = {p["print_order"]: {r["frame"]: r["methods"]["zxing"] for r in p["frames"]}
               for p in previous["passages"]}
    adjusted = []
    for reference in references:
        ref = list(reference)
        prior = history[ref[3]]
        hits = [k for k, value in prior.items() if value[0]]
        ref[10], ref[11], ref[13] = len(hits), sum(v[1] for v in prior.values()), min(hits) if hits else None
        adjusted.append(tuple(ref))
    orders = iter(ref[3] for ref in adjusted)
    current_frame = -1

    def frame_context(image, regions):
        nonlocal current_frame
        current_frame += 1
        if not regions:
            return current_frame, False, (0, 0)
        dark, duration = timed(lambda: is_low_brightness(*scene_brightness(image)))
        return current_frame, dark, tuple(t / regions for t in duration)

    def measure_region(order, crop, half, expected, context):
        camera_frame, dark, scene_time = context
        expected_hex = expected.hex()
        raw, raw_time = timed(decode, crop)
        original = serialize(raw, half, expected_hex, raw_time)
        old = history[order].pop(camera_frame)
        if (original[:2], sorted(original[4])) != (old[:2], sorted(old[4])):
            raise ValueError(f"Prior ZXing output differs: {name}, print {order}, frame {camera_frame}")

        clahe_result, retinex_result = [], []
        clahe_time, retinex_time = (0, 0), (0, 0)
        retinex_attempted = False
        if not raw:
            clahe_result, clahe_time = timed(lambda: decode(clahe.apply(cv.cvtColor(crop, cv.COLOR_BGR2GRAY))))
            (retinex_result, retinex_attempted), retinex_time = timed(
                read_retinex_retry, decode, model, crop, scene_dark=dark)

        clahe_only = serialize(raw or clahe_result, half, expected_hex, add_time(raw_time, clahe_time))
        adaptive = serialize(raw or retinex_result, half, expected_hex, add_time(raw_time, scene_time, retinex_time),
                             retinex_attempted)
        retry_combined = not (raw or clahe_result)
        combined = serialize(raw or clahe_result or retinex_result, half, expected_hex,
                             add_time(raw_time, clahe_time, scene_time, retinex_time if retry_combined else (0, 0)),
                             retinex_attempted and retry_combined)
        key = name, order, camera_frame
        prior_adaptive = old_adaptive.pop(key)
        if (adaptive[0], adaptive[1], adaptive[3], sorted(adaptive[4])) != prior_adaptive:
            raise ValueError(f"Prior adaptive ZXing output differs: {key!r}")
        assert not original[0] or all(v[0] for v in (clahe_only, adaptive, combined))
        assert not clahe_only[0] or combined[0]
        return original, clahe_only, adaptive, combined, not bool(raw)

    result = measure_video((index, name, adjusted), dataset=args.dataset, payloads=payloads,
                           make_readers=lambda: next(orders), measure_frame=measure_region,
                           frame_context=frame_context)
    assert not any(history.values()), name
    return result


def load_adaptive_reference(path):
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        old = {(r[0], r[1], r[2]): (r[6], r[8], r[4], sorted(json.loads(r[14])))
               for r in workbook["Kareler"].iter_rows(min_row=2, values_only=True)}
        assert len(old) == 22801
        return old
    finally:
        workbook.close()


def summarize_method(passages, method):
    results = [row[method + 2] for _, series in passages for row in series]
    latency = [first for ref, series in passages for _, first in (passage_outcome(ref, series, method),)
               if first is not None]
    cpu = [r[2][0] for r in results]
    wall = [r[2][1] for r in results]
    clahe_attempts = sum(row[-1] for _, series in passages for row in series) if method in (1, 3) else 0
    return [METHODS[method], len(passages), len(latency), len(results), sum(r[0] for r in results),
            sum(r[1] for r in results), clahe_attempts, sum(r[3] for r in results),
            np.median(latency) if latency else None, sum(cpu) / 1e9, sum(wall) / 1e9,
            *describe(cpu, 1e6), *describe(wall, 1e6)]


def compare_runs(sheet, by_light, old_file):
    sheet.append(["Yöntem", "Ölçüm koşusu", "Toplam doğru baskı / 360", "Loşta doğru baskı / 120",
                  "Toplam doğru kare / 22.801", "Loşta doğru kare / 6.531", "Yanlış içerikli kare",
                  "Toplam CPU (s)", "Loşta CPU (s)", "Medyan ROI CPU (ms)", "Retinex denemesi"])
    for method in range(len(METHODS)):
        all_rows, dim = by_light["Tümü"][method], by_light["Loş"][method]
        sheet.append([METHODS[method], "Yeni ZXing koşusu", all_rows[2], dim[2], all_rows[4], dim[4], all_rows[5],
                      all_rows[9], dim[9], all_rows[12], all_rows[7]])
    archive = json.loads(old_file.read_text())
    old = {(r["Grup"], r["Yöntem"]): r for r in archive["summary"] if r["Aile"] == BENCHMARK}
    for name in REST:
        all_rows, dim = old["Tümü", name], old["Loş", name]
        assert all_rows["ROI sayısı"] == 22801 and dim["ROI sayısı"] == 6531
        sheet.append([name, "Önceki major revizyon koşusu", all_rows["Doğru geçiş"], dim["Doğru geçiş"],
                      all_rows["Doğru kare"], dim["Doğru kare"], all_rows["Yanlış içerikli kare"],
                      all_rows["ROI CPU toplam (sn)"], dim["ROI CPU toplam (sn)"],
                      all_rows["ROI CPU Medyan (ms)"], all_rows["Retinex tetikleme"]])


def append_method_notes(sheet):
    for row in (
        ("Kapsam", "Aynı 72 video, 360 baskı geçişi ve 22.801 tam görünür QR bölgesi. ZXing-C++ ve ZXing-C++ + Retinex’in eski doğru/yanlış sonuçları ve dönen baytları kare bazında eşleşti."),
        ("CLAHE", "ZXing özgün bölgede içerik döndürmediğinde, özgün gri ROI’ye clipLimit 2,0 ve 8×8 karo ile CLAHE uygulandı. Aynı ZXing-C++ okuyucusu yeniden çalıştırıldı."),
        ("Loşsa Retinex", "Birleşik akışta ZXing ve CLAHE sonuçsuz kalırsa tam sahne ve özgün QR bölgesi için medyan ≤80 ve P90 ≤135 koşulu aranır. Retinex özgün BGR bölgesine uygulanır. Kırpılmış çıktı ZXing-C++ ile okunur."),
        ("Zaman", "Yeni koşuda dört ZXing akışı aynı tek çalışan üzerinde ölçülen aşama süreleriyle karşılaştırıldı. Tam sahne aydınlık kontrolünün süresi görünür ROI’lere paylaştırıldı. Video okuma, ROI çıkarma ve model yükleme CPU süreleri toplam dışında."),
        ("Koşu kaynağı", "Pyzbar, OpenCV ve WeChatQRCode satırları aynı ROI’lerdeki önceki major revizyon koşusundan alındı. Bu satırların CPU süreleri bu çalıştırmada tekrar ölçülmedi."),
        ("Başarı", "Beklenen baytları en az bir tam görünür karede döndüren baskı geçişi başarılıdır. QR merkezi için aynı ROI kabul kuralı kullanıldı. İlk okuma süresi 30 FPS nominal video zamanından hesaplandı."),
    ):
        sheet.append(row)


def write_workbook(args, passages):
    workbook = Workbook()
    overview = workbook.active
    overview.title = "Genel Karşılaştırma"
    light_sheet = workbook.create_sheet("Işık Koşuluna Göre")
    light_sheet.append(HEADER)
    differences = workbook.create_sheet("Eşleştirilmiş Farklar")
    differences.append(["Işık", "Temel", "Karşılaştırma", "Ek doğru geçiş", "Kaybedilen geçiş", "Ek doğru kare",
                        "Kaybedilen kare", "Ortak doğru geçiş", "Daha erken", "Aynı ilk okuma", "Daha geç",
                        "Medyan ilk okuma farkı (ms)"])
    per_print = workbook.create_sheet("Baskı Türüne Göre")
    per_print.append(["Işık", "Baskı türü", *HEADER[1:]])
    details = workbook.create_sheet("Baskı Geçişleri")
    details.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "Yöntem", "Doğru kare",
                    "İlk doğru okuma (ms)", "Retinex denemesi"])
    frame_sheet = workbook.create_sheet("QR Bölgesi Kareleri")
    frame_sheet.append(["Video", "Baskı sırası", "Kare", "Sahne loş", "CLAHE denendi",
                        *[f"{name} / {field}" for name in METHODS for field in
                          ("doğru", "yanlış", "Retinex", "CPU (ms)", "duvar (ms)", "çıktı (hex)")]])
    groups = defaultdict(list)
    prints = defaultdict(list)
    for ref, series in passages:
        groups[ref[1]].append((ref, series))
        prints["Tümü", ref[4]].append((ref, series))
        prints[ref[1], ref[4]].append((ref, series))
        for method, name in enumerate(METHODS):
            hits, latency = passage_outcome(ref, series, method)
            details.append([ref[5], ref[1], ref[0], ref[2], ref[3], ref[4], name, len(hits), latency,
                            sum(row[method + 2][3] for row in series)])
        for frame, (_, dark, _), *values, tried_clahe in series:
            frame_sheet.append([ref[5], ref[3], frame, dark, tried_clahe,
                                *[part for hit, wrong, timing, retry, payload in values for part in
                                  (hit, wrong, retry, timing[0] / 1e6, timing[1] / 1e6, json.dumps(payload))]])
    by_light = {}
    for light in LIGHTS:
        subset = passages if light == "Tümü" else groups[light]
        by_light[light] = [summarize_method(subset, method) for method in range(len(METHODS))]
        for result in by_light[light]:
            light_sheet.append([light, *result])
            print(light, result[:11], flush=True)
        for first, second in ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3)):
            differences.append([light, METHODS[first], METHODS[second], *paired(subset, first, second)])
    for key, subset in sorted(prints.items()):
        for method in range(len(METHODS)):
            per_print.append([*key, *summarize_method(subset, method)])
    compare_runs(overview, by_light, args.revision / "ozet_ve_dogrulama.json")
    notes = workbook.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    append_method_notes(notes)
    for sheet in workbook:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 46
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[get_column_letter(cell.column)].width = 22
    for sheet, cols, width in ((overview, ("A", "B"), 43), (light_sheet, ("B",), 48),
                               (differences, ("B", "C"), 48), (per_print, ("C",), 48),
                               (details, ("A", "G"), 47), (frame_sheet, ("A",), 47), (notes, ("B",), 112)):
        for col in cols:
            sheet.column_dimensions[col].width = width
    for row in notes.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[row[0].row].height = 48
    for sheet, first_col, last_col in ((overview, 8, 10), (light_sheet, 10, 20), (per_print, 11, 21)):
        for row in sheet.iter_rows(min_row=2, min_col=first_col, max_col=last_col):
            for cell in row:
                cell.number_format = "0.000"
    temporary = args.output.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    workbook.close()
    check = load_workbook(temporary, read_only=True)
    try:
        assert check["Genel Karşılaştırma"].max_row == 11
        assert check["Baskı Geçişleri"].max_row == 1441
        assert check["QR Bölgesi Kareleri"].max_row == 22802
    finally:
        check.close()
    temporary.replace(args.output)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--adaptive-reference", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.workers != 1:
        parser.error("Use a new output file and --workers 1.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.skip_zxing, args.wechat_models = False, None
    decoder = DecoderComparators(args)
    model = load_model()
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    old = load_adaptive_reference(args.adaptive_reference)
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    passages = []
    for index, job in enumerate(jobs, 1):
        passages.extend(measure_video_methods(job, args, payloads, decoder.read_zxing, clahe, model, old))
        if index % 8 == 0:
            print(f"{index}/72", flush=True)
    assert not old
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    write_workbook(args, passages)


if __name__ == "__main__":
    main()
