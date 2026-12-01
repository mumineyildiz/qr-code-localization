"""Measure OpenCV reads with adaptive Retinex on all 72 annotated videos."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from time import thread_time

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video, score, summarize
from compare_rotation import LIGHTS, SUMMARY_HEADERS, frame_context, paired
from qr_kod_okuma_opencv_retinex import OpenCVRetinexReader
from qr_reader_demo_v2 import OpenCVReader
from qr_video_common import DecodeTimer


METHODS = ("OpenCV", "Loşta Retinex → OpenCV", "OpenCV → loşta Retinex → OpenCV")
HEADERS = [*SUMMARY_HEADERS[:-1], "Retinex uygulanan kare", "Retinex sonrasında doğru kare"]


def make_readers():
    return OpenCVReader(), OpenCVRetinexReader(model_threads=1)


def outcome(readings, duration, half, payload):
    plausible = [r for r in readings if r.quad is None or np.linalg.norm(r.quad.mean(axis=0) - half) <= half * .60]
    return (any(r.payload == payload for r in plausible), any(r.payload != payload for r in plausible), duration,
            any(r.payload == payload and r.method == "opencv_retinex" for r in plausible))


def measure_frame(readers, frame, half, payload, context):
    dark, scene_ms, regions = context
    baseline, retinex = readers

    start = thread_time()
    original = baseline.read(frame, DecodeTimer())
    original_ms = (thread_time() - start) * 1000
    start = thread_time()
    eligible = retinex.should_enhance(frame, dark)
    gate_ms = (thread_time() - start) * 1000

    enhanced, enhanced_ms = [], 0.0
    if eligible:
        start = thread_time()
        enhanced = retinex.read_enhanced(frame, DecodeTimer())
        enhanced_ms = (thread_time() - start) * 1000
    retried = eligible and not original
    scene_share = scene_ms / regions
    raw = outcome(original, original_ms, half, payload)
    first = outcome(enhanced if eligible else original,
                    scene_share + gate_ms + (enhanced_ms if eligible else original_ms), half, payload)
    fallback = outcome(enhanced if retried else original,
                       scene_share + original_ms + (0 if original else gate_ms) + (enhanced_ms if retried else 0),
                       half, payload)
    assert not raw[0] or fallback[0]
    return raw, first, fallback, eligible, retried


def measure_all(args):
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    opencv_jobs = []
    for index, name, refs in jobs:
        adjusted = []
        for ref in refs:
            row = list(ref)
            row[10], row[11], row[13] = ref[18], ref[19], ref[21]
            adjusted.append(tuple(row))
        opencv_jobs.append((index, name, adjusted))

    measure = partial(measure_video, dataset=args.dataset, payloads=payloads, make_readers=make_readers,
                      measure_frame=measure_frame, frame_context=frame_context, preserve_baseline=False)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(measure, job): (job[0], job[1]) for job in opencv_jobs}
        for future in as_completed(futures):
            index, name = futures[future]
            results[index] = future.result()
            print(f"{len(results)}/72 {name}", flush=True)
    passages = [item for index in sorted(results) for item in results[index]]
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    return passages


def summary(passages, i):
    frames = [row for _, series in passages for row in series]
    attempts = sum(row[i + 4] for row in frames) if i else 0
    return [*summarize(passages, i, METHODS), attempts, sum(row[i + 2][3] for row in frames)]


def save_workbook(path, passages):
    workbook = Workbook()
    overview = workbook.active
    overview.title = "Işık Koşuluna Göre"
    overview.append(["Çekim koşulu", *HEADERS])
    effects = workbook.create_sheet("Eşleştirilmiş Fark")
    effects.append(["Çekim koşulu", "Temel", "Karşılaştırma", "Ek okunan geçiş", "Kaybedilen geçiş",
                    "Ek doğru kare", "Kaybedilen doğru kare", "Ortak okunan geçiş", "Daha erken ilk okuma",
                    "Aynı ilk okuma", "Daha geç ilk okuma", "Medyan süre farkı (ms)"])
    grouped = workbook.create_sheet("Baskı ve Çekim Açısı")
    grouped.append(["Çekim koşulu", "Gruplama", "Değer", *HEADERS])
    details = workbook.create_sheet("Geçişler")
    details.append(["QR", "Işık", "Çekim açısı (°)", "Baskı sırası", "Baskı koşulu", "Video",
                    "İlk tam görünür kare", "Son tam görünür kare", "Baskı-kare", "Yöntem", "Sonuç", "Doğru kare",
                    "Yanlış içerikli kare", "İlk doğru kare", "İlk doğru okumaya süre (ms)", "OpenCV'ye göre geçiş farkı"])
    frames = workbook.create_sheet("Baskı Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Loş sahne", "Retinex'e uygun", "Retinex ile yeniden denendi",
                   *[f"{name} {metric}" for name in METHODS for metric in ("doğru", "yanlış içerik", "ROI CPU (ms)")]])
    notes = workbook.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    for row in [
        ("Veri", "72 video, 360 baskı geçişi ve 22.801 tam görünür baskı-kare. Her yöntem aynı QR bölgelerinde ve beklenen QR içeriğiyle ölçüldü. OpenCV temel okuma sayıları, yanlış içerik sayıları ve ilk doğru kareler önceki raporla doğrulandı."),
        ("Çözücü", "Üç akışın tamamı cv.QRCodeDetector kullanır. İyileştirme, LOL-v1 üzerinde eğitilen modelin Retinex aydınlatma katmanıdır. Çekim etiketleri yalnızca rapor gruplarını oluşturmak için kullanıldı."),
        ("Loşluk", "Tam kare önizleme ve kırpılmış QR bölgesi için medyan ≤80 ve P90 ≤135 koşulu. Baştan Retinex akışı uygun kareyi aydınlatıp çözer. Yeniden deneme akışı, özgün OpenCV çağrısı QR içeriği döndürmediğinde ve kare uygunsa aydınlatıp tekrar çözer."),
        ("CPU ölçümü", "Tek iş parçacığında her karede özgün çözümlemenin ve koşul uygunsa Retinex ile OpenCV çözümlemesinin süreleri ölçüldü. Akışların maliyeti çalıştırdıkları aşamaların toplamıdır. Sahne maliyeti görünür QR bölgeleri arasında paylaştırıldı. Video girişi ve bölge kırpma hariçtir."),
        ("İlk doğru okuma", "30 FPS üzerinden, QR baskısının ilk tam görünür karesinden ilk doğru içeriğin okunduğu kareye kadar ölçüldü. Negatif fark, ikinci yöntemin daha erken okuduğunu gösterir."),
    ]:
        notes.append(row)

    for label in ("Tümü", *LIGHTS):
        subset = passages if label == "Tümü" else [p for p in passages if p[0][1] == label]
        for i in range(len(METHODS)):
            row = [label, *summary(subset, i)]
            overview.append(row)
            print(row, flush=True)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            row = [label, METHODS[a], METHODS[b], *paired(subset, a, b)]
            effects.append(row)
            print(row, flush=True)

    groups = defaultdict(list)
    for ref, series in passages:
        passage = ref, series
        for label, value in (("Çekim açısı (°)", ref[2]), ("Baskı", ref[4])):
            groups[(ref[1], label, value)].append(passage)
        read_before = bool(score(passage, 0)[2])
        for i, name in enumerate(METHODS):
            first, latency, hits, wrong = score(passage, i)
            change = int(bool(hits)) - int(read_before)
            details.append([*ref, name, "Okundu" if hits else "Okunamadı", hits, wrong, first, latency, change])
        for frame, context, base, first, fallback, eligible, retried in series:
            frames.append([ref[5], ref[3], frame, context[0], eligible, retried, *base[:3], *first[:3], *fallback[:3]])
    for key, subset in groups.items():
        for i in range(len(METHODS)):
            grouped.append([*key, *summary(subset, i)])

    for ws in workbook:
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        ws.row_dimensions[1].height = 49
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(cell.column)].width = 23
    for ws, columns, pattern in ((overview, (6, 9), "0.00%"), (grouped, (8, 11), "0.00%"),
                                 (overview, (11, 12, 13), "0.00"), (grouped, (13, 14, 15), "0.00"),
                                 (effects, (12,), "0.00"), (details, (15,), "0.00"), (frames, (9, 12, 15), "0.00")):
        for column in columns:
            for row in ws.iter_rows(min_row=2, min_col=column, max_col=column):
                row[0].number_format = pattern
    for ws, column in ((overview, "B"), (effects, "B"), (effects, "C"), (grouped, "D"),
                       (details, "F"), (details, "J"), (frames, "A")):
        ws.column_dimensions[column].width = 44
    notes.column_dimensions["B"].width = 120
    for cell in list(notes["B"])[1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[cell.row].height = 49

    temporary = path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    check = load_workbook(temporary, read_only=True)
    try:
        assert check["Geçişler"].max_row == 1081 and check["Baskı Kareleri"].max_row == 22802
    finally:
        check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    save_workbook(args.output, measure_all(args))


if __name__ == "__main__":
    main()
