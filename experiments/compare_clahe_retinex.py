"""Compare CLAHE and adaptive Retinex retries on the 72 annotated videos."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import thread_time

import cv2 as cv
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video, score, summarize
from compare_opencv_retinex import outcome
from compare_rotation import LIGHTS, SUMMARY_HEADERS, frame_context, paired
from qr_kod_asil_okuma_v2 import PyzbarReader, valid_quad
from qr_kod_asil_okuma_v2_clahe import CLAHEReader
from qr_kod_asil_okuma_v2_retinex_sonra_dondurme import AdaptiveRetinexReader
from qr_pyzbar_region_retry import read_enhanced_region
from qr_video_common import DecodeTimer, Reading


METHODS = (
    "Pyzbar V2",
    "V2 + bölge CLAHE",
    "V2 + adaptif Retinex",
    "V2 → CLAHE → loşta Retinex",
    "V2 → CLAHE → loşta Retinex → Retinex çıktısına CLAHE",
)
STAGES = ("Özgün bölgede CLAHE", "Retinex", "Retinex çıktısında CLAHE")
SUMMARY = [*SUMMARY_HEADERS[:-1], "Toplam ROI CPU (sn)", *[f"{s} denemesi" for s in STAGES]]
REFERENCE_DIR = Path(__file__).resolve().parent / "results"


def make_readers():
    return AdaptiveRetinexReader(model_threads=1), CLAHEReader()


def read_clahe(reader, gray, timer):
    """Match the direct decode used by the standalone CLAHE reader."""
    enhanced = reader.process_region(gray)
    readings = []
    for symbol in timer.call(reader.decode, enhanced, symbols=reader.qr_only):
        hull = cv.convexHull(np.asarray(symbol.polygon, dtype=np.int32)) if symbol.polygon else None
        quad = valid_quad(hull, enhanced.shape) if hull is not None and len(hull) == 4 else None
        readings.append(Reading(symbol.data, quad, reader.retry_method))
    return readings


def measure_frame(readers, image, half, payload, context):
    reader, clahe_reader = readers
    dark, scene_ms, regions = context
    scene_ms /= regions
    timer = DecodeTimer()
    start = thread_time()
    original = PyzbarReader.read(reader, image, timer)
    base_ms = (thread_time() - start) * 1000

    def result(readings, elapsed, clahe=False, retinex=False, same_frame=False):
        return (*outcome(readings, elapsed, half, payload)[:3], (clahe, retinex, same_frame))

    base = result(original, base_ms)
    if original or min(image.shape[:2]) < 2:
        gated = result(original, base_ms + scene_ms)
        return base, base, gated, gated, gated

    start = thread_time()
    from_clahe = read_clahe(clahe_reader, reader.previous_gray, timer)
    clahe_ms = (thread_time() - start) * 1000
    clahe = result(from_clahe, base_ms + clahe_ms, clahe=True)

    start = thread_time()
    eligible = reader.should_retry_low_light(image, dark)
    gate_ms = (thread_time() - start) * 1000
    from_retinex, retinex_ms = [], 0.0
    if eligible:
        enhancer = reader.get_enhancer()
        start = thread_time()
        brightened = enhancer.brighten_gray(image)
        from_retinex = read_enhanced_region(enhancer, brightened, enhancer.detector, timer, reader.retry_method)
        retinex_ms = (thread_time() - start) * 1000

    adaptive = result(from_retinex, base_ms + scene_ms + gate_ms + retinex_ms, retinex=eligible)
    if from_clahe:
        combined = result(from_clahe, base_ms + clahe_ms + scene_ms, clahe=True)
        return base, clahe, adaptive, combined, combined

    combined = result(from_retinex, base_ms + clahe_ms + scene_ms + gate_ms + retinex_ms,
                      clahe=True, retinex=eligible)
    if not eligible or from_retinex:
        return base, clahe, adaptive, combined, combined

    start = thread_time()
    from_both = read_clahe(clahe_reader, brightened, timer)
    both_ms = (thread_time() - start) * 1000
    cascade = result(from_both, combined[2] + both_ms, clahe=True, retinex=True, same_frame=True)
    return base, clahe, adaptive, combined, cascade


def measure_all(args):
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    run = partial(measure_video, dataset=args.dataset, payloads=payloads, make_readers=make_readers,
                  measure_frame=measure_frame, frame_context=frame_context)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            index, name, _ = futures[future]
            results[index] = future.result()
            print(f"{len(results)}/72 {name}", flush=True)
    passages = [passage for index in sorted(results) for passage in results[index]]
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    return passages


def verify_standalone_readers(passages, clahe_path, retinex_path):
    clahe_book = load_workbook(clahe_path, read_only=True, data_only=True)
    retinex_book = load_workbook(retinex_path, read_only=True, data_only=True)
    try:
        clahe = {(r[5], r[3]): (r[11], r[12], r[14]) for r in
                 clahe_book["Geçişler"].iter_rows(min_row=2, values_only=True) if r[6] == METHODS[1]}
        retinex = {(r[0], r[1], r[2]): (r[4], r[6], r[14]) for r in
                   retinex_book["Baskı Kareleri"].iter_rows(min_row=2, values_only=True)}
    finally:
        clahe_book.close()
        retinex_book.close()
    for passage in passages:
        ref, series = passage
        first, _, correct, wrong = score(passage, 1)
        key = ref[5], ref[3]
        assert (correct, wrong, first) == clahe.pop(key), key
        for frame, _, _, clahe_score, adaptive, combined, cascade in series:
            assert (adaptive[0], adaptive[1], adaptive[3][1]) == retinex.pop((*key, frame)), (*key, frame)
            assert not clahe_score[0] or combined[0], (*key, frame)
            assert not combined[0] or cascade[0], (*key, frame)
    assert not clahe and not retinex


def summarize_method(passages, method):
    results = [frame[method + 2] for _, series in passages for frame in series]
    duration = sum(duration for _, _, duration, _ in results) / 1000
    attempts = [sum(result[3][stage] for result in results) for stage in range(len(STAGES))]
    return [*summarize(passages, method, METHODS), duration, *attempts]


def save_workbook(path, passages):
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Işık Koşuluna Göre"
    summary.append(["Işık", *SUMMARY])
    groups = workbook.create_sheet("Baskı ve Açı")
    groups.append(["Işık", "Gruplama", "Koşul", *SUMMARY])
    differences = workbook.create_sheet("Eşleştirilmiş Fark")
    differences.append(["Işık", "Temel", "Karşılaştırma", "Ek okunan geçiş", "Kaybedilen geçiş",
                        "Ek doğru kare", "Kaybedilen doğru kare", "Ortak okunan geçiş", "Daha erken",
                        "Aynı ilk okuma", "Daha geç", "Medyan ilk okuma farkı (ms)"])
    details = workbook.create_sheet("Geçişler")
    details.append(["QR", "Işık", "Açı (°)", "Baskı sırası", "Baskı koşulu", "Video",
                    "İlk tam görünür kare", "Son tam görünür kare", "Kare sayısı", "Yöntem", "Doğru okundu",
                    "İlk doğru kare", "İlk doğru okumaya süre (ms)", "Doğru kare", "Yanlış içerikli kare",
                    "Toplam ROI CPU (ms)", *[f"{s} denemesi" for s in STAGES]])
    frames = workbook.create_sheet("Baskı Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Loş sahne", *[
        f"{method} / {metric}" for method in METHODS
        for metric in ("doğru", "yanlış içerik", "ROI CPU (ms)", *STAGES)]])
    notes = workbook.create_sheet("Yöntem")
    for row in (
        ("Alan", "Açıklama"),
        ("Veri", "72 video, 360 baskı geçişi, 22.801 tam görünür QR bölgesi karesi ve 30 FPS. Doğru okuma için çözülen içerik beklenen QR baytlarıyla eşleşmeli."),
        ("Yeniden deneme", "Her akış ilk döndürülen içerikte durur. Özgün bölgeye CLAHE ilk ek adımdır. Sırasıyla clipLimit=2, 8×8 karo ve doğrudan Pyzbar kullanılır."),
        ("Retinex", "Kamera sahnesi ve özgün QR bölgesi medyan ≤80 ve P90 ≤135 ise mevcut modelin aydınlatma aşaması özgün BGR bölgesine uygulanır. Önceki CLAHE çıktısı modele aktarılmaz."),
        ("Retinex çıktısında CLAHE", "Son sürüm, önceki tüm denemeler sonuçsuz ise aynı Retinex çıktısına CLAHE uygular ve doğrudan Pyzbar ile tekrar dener."),
        ("CPU süresi", "Aynı karede her aşama bir kez ölçülüp akışın kullandığı aşamalar toplanır. Sahne parlaklığı maliyeti, karedeki görünür QR bölgeleri arasında paylaştırılır. Video açma, bölge çıkarımı ve model kurulum süresi kapsam dışıdır."),
        ("Doğrulama", "Pyzbar V2 ve CLAHE'nin baskı sonuçları önceki Excel dosyaları ile, adaptif Retinex'in doğru/yanlış okumaları ve deneme sayıları kare bazında doğrulandı."),
    ):
        notes.append(row)
    for light in ("Tümü", *LIGHTS):
        subset = passages if light == "Tümü" else [p for p in passages if p[0][1] == light]
        for i in range(len(METHODS)):
            row = summarize_method(subset, i)
            summary.append([light, *row])
            print(light, row, flush=True)
        for field, index in (("Baskı koşulu", 4), ("Çekim açısı", 2)):
            for key in sorted({ref[index] for ref, _ in subset}):
                group = [p for p in subset if p[0][index] == key]
                for i in range(len(METHODS)):
                    groups.append([light, field, key, *summarize_method(group, i)])
        for first, second in ((0, 3), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)):
            differences.append([light, METHODS[first], METHODS[second], *paired(subset, first, second)])
    for passage in passages:
        ref, series = passage
        for i, name in enumerate(METHODS):
            first, latency, correct, wrong = score(passage, i)
            results = [frame[i + 2] for frame in series]
            attempts = [sum(result[3][stage] for result in results) for stage in range(len(STAGES))]
            details.append([*ref, name, first is not None, first, latency, correct, wrong,
                            sum(result[2] for result in results), *attempts])
        for frame, context, *results in series:
            frames.append([ref[5], ref[3], frame, context[0], *[
                value for correct, wrong, cpu, attempts in results
                for value in (correct, wrong, cpu, *attempts)]])
    for sheet in workbook:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 46
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[get_column_letter(cell.column)].width = 24
    for sheet, method_col in ((summary, "B"), (groups, "D"), (details, "J"), (differences, "B"), (differences, "C")):
        sheet.column_dimensions[method_col].width = 57
    frames.column_dimensions["A"].width = 48
    details.column_dimensions["F"].width = 48
    notes.column_dimensions["B"].width = 110
    for cell in list(notes["B"])[1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[cell.row].height = 38
    for sheet, offset in ((summary, 1), (groups, 3)):
        for row in sheet.iter_rows(min_row=2):
            for col in (4, 7):
                row[offset + col].number_format = "0.00%"
            for col in (9, 10, 11, 12):
                row[offset + col].number_format = "0.00"
    temporary = path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    workbook.close()
    check = load_workbook(temporary, read_only=True)
    try:
        assert check["Geçişler"].max_row == 1801 and check["Baskı Kareleri"].max_row == 22802
    finally:
        check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--clahe-reference", type=Path,
                        default=REFERENCE_DIR / "72_video_qr_clahe_esikleme_karsilastirmasi.xlsx")
    parser.add_argument("--retinex-reference", type=Path,
                        default=REFERENCE_DIR / "72_video_qr_retinex_sonra_dondurme_karsilastirmasi.xlsx")
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    passages = measure_all(args)
    verify_standalone_readers(passages, args.clahe_reference, args.retinex_reference)
    save_workbook(args.output, passages)


if __name__ == "__main__":
    main()
