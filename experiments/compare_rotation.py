"""Measure the 180°/90° retry on all annotated QR passages."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import thread_time

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_readings, measure_video, median, score, summarize
from qr_kod_asil_okuma_v2_adaptif_unet import AdaptiveUNetReader, scene_brightness
from qr_kod_asil_okuma_v2_dondurme import ROTATIONS, RotationReader
from qr_video_isik_tahmini import is_low_brightness


METHODS = ("Adaptif Retinex + U-Net", "Adaptif + 180° ve 90°")
LIGHTS = ("Aydınlık", "Loş", "Parlak ışık")
SUMMARY_HEADERS = ["Yöntem", "Baskı geçişi", "Doğru geçiş", "Okunamayan geçiş", "Geçiş başarısı", "Baskı-kare",
                   "Doğru kare", "Doğru kare oranı", "Yanlış içerikli kare", "Medyan ilk okuma (ms)",
                   "Medyan ROI CPU (ms)", "p95 ROI CPU (ms)", "U-Net denemesi"]
FLOW_NOTES = (
    ("Karşılaştırılan akışlar", "Adaptif okuyucu, V2 sonuçsuz ve düşük aydınlatma koşulu sağlanıyorsa Retinex + U-Net dener. Döndürmeli sürüm, V2 başarısız olduğunda önce 180°, sonra özgün görüntüden 90° saat yönünde Pyzbar dener. İlk çözülen içerikte deneme sırası durur."),
)


def make_readers():
    return AdaptiveUNetReader(model_threads=1), RotationReader(model_threads=1)


def frame_context(frame, regions):
    start = thread_time()
    dark = is_low_brightness(*scene_brightness(frame))
    return dark, (thread_time() - start) * 1000, regions


def measure_frame(readers, image, half, payload, context):
    dark, gate_ms, regions = context
    base, rotation = readers
    start_enhancement = base.attempts, rotation.attempts
    start_rotations = tuple(rotation.rotation_attempts)
    rows = []
    observed_methods = set()
    for reader in readers:
        readings, elapsed = measure_readings(reader, image, half, scene_dark=dark)
        observed_methods = {r.method for r in readings if r.payload == payload}
        rows.append((bool(observed_methods), any(r.payload != payload for r in readings),
                     elapsed + gate_ms / regions, reader.retry_method in observed_methods))
    tried = tuple(end > start for start, end in zip(start_rotations, rotation.rotation_attempts))
    rotation_hits = tuple(method in observed_methods for _, method in ROTATIONS)
    enhancement_attempts = tuple(reader.attempts > start for reader, start in zip(readers, start_enhancement))
    assert not any(enhancement_attempts) or dark
    assert all(not hit or attempted for hit, attempted in zip(rotation_hits, tried))
    return (*rows, tried, rotation_hits, enhancement_attempts)


def measure_all(args, *, reader_factory=make_readers, frame_measurement=measure_frame):
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    wb = load_workbook(args.adaptive_reference, read_only=True, data_only=True)
    adaptive = {
        (row[5], row[3]): row for row in wb["Geçişler"].iter_rows(min_row=2, values_only=True)
    }
    wb.close()
    assert len(adaptive) == 360
    adapted_jobs = []
    for index, name, refs in jobs:
        records = []
        for ref in refs:
            previous = adaptive[name, ref[3]]
            assert ref[:9] == previous[:9]
            record = list(ref)
            record[10], record[11], record[13] = previous[12], previous[18], previous[14]
            records.append(tuple(record))
        adapted_jobs.append((index, name, records))
    measure = partial(measure_video, dataset=args.dataset, payloads=payloads, make_readers=reader_factory,
                      measure_frame=frame_measurement, frame_context=frame_context, preserve_baseline=False)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(measure, job): (job[0], job[1]) for job in adapted_jobs}
        for future in as_completed(pending):
            index, name = pending[future]
            results[index] = future.result()
            print(f"{len(results)}/72 {name}", flush=True)
    passages = [passage for index in sorted(results) for passage in results[index]]
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    return passages


def summary(passages, i, methods=METHODS):
    attempts = sum(row[6][i] for _, series in passages for row in series)
    return [*summarize(passages, i, methods), attempts]


def paired(passages, first=0, second=1):
    gains = losses = 0
    deltas = []
    for passage in passages:
        before, after = score(passage, first)[1], score(passage, second)[1]
        if before is None and after is not None:
            gains += 1
        if before is not None and after is None:
            losses += 1
        if before is not None and after is not None:
            deltas.append(after - before)
    frames = [row for _, series in passages for row in series]
    added_frames = sum(not r[first + 2][0] and r[second + 2][0] for r in frames)
    lost_frames = sum(r[first + 2][0] and not r[second + 2][0] for r in frames)
    return [gains, losses, added_frames, lost_frames, len(deltas), sum(d < 0 for d in deltas),
            sum(d == 0 for d in deltas), sum(d > 0 for d in deltas), median(deltas)]


def rotation_counts(frames, i):
    return [sum(row[4][i] for row in frames), sum(row[5][i] for row in frames),
            sum(row[5][i] and not row[2][0] for row in frames)]


def verify_reference(passages, path, *, frame_columns=(8, 10, 6)):
    workbook = load_workbook(path, read_only=True, data_only=True)
    reference = {(row[0], row[1], row[2]): tuple(row[i] for i in frame_columns)
                 for row in workbook["Baskı Kareleri"].iter_rows(min_row=2, values_only=True)}
    workbook.close()
    assert len(reference) == 22801
    for ref, series in passages:
        for frame, _, base, _, _, _, retries, *_ in series:
            assert (base[0], base[1], retries[0]) == reference.pop((ref[5], ref[3], frame)), (ref[5], ref[3], frame)
    assert not reference


def save_workbook(path, passages, *, methods=METHODS, enhancement="U-Net", flow_notes=FLOW_NOTES,
                  total_cpu=False):
    summary_headers = [*SUMMARY_HEADERS[:-1], f"{enhancement} denemesi"]
    if total_cpu:
        summary_headers.append("Toplam ROI CPU (sn)")

    def report_summary(subset, method):
        row = summary(subset, method, methods)
        if total_cpu:
            row.append(sum(f[method + 2][2] for _, series in subset for f in series) / 1000)
        return row

    wb = Workbook()
    overall = wb.active
    overall.title = "Işık Koşuluna Göre"
    overall.append(["Çekim koşulu", *summary_headers])

    effects = wb.create_sheet("Eşleştirilmiş Fark")
    effects.append(["Çekim koşulu", "Yeni okunan geçiş", "Kaybedilen geçiş", "Ek doğru kare", "Kaybedilen doğru kare",
                    "Ortak okunan geçiş", "Erken ilk okuma", "Aynı ilk okuma", "Geç ilk okuma", "Medyan süre farkı (ms)"])

    angles = wb.create_sheet("Döndürme Açıları")
    angles.append(["Çekim koşulu", "Uygulanan döndürme", "Deneme", "Doğru okuma", "Adaptife göre ek doğru kare"])

    grouped = wb.create_sheet("Baskı ve Çekim Açısı")
    grouped.append(["Çekim koşulu", "Gruplama", "Değer", *summary_headers])

    details = wb.create_sheet("Geçişler")
    details.append(["QR", "Işık", "Çekim açısı (°)", "Baskı sırası", "Baskı koşulu", "Video",
                    "İlk tam görünür kare", "Son tam görünür kare", "Baskı-kare", "Adaptif sonuç", "Döndürmeli sonuç",
                    "Adaptif doğru kare", "Döndürmeli doğru kare", "Adaptif ilk doğru kare", "Döndürmeli ilk doğru kare",
                    "Adaptif ilk okuma (ms)", "Döndürmeli ilk okuma (ms)", "Adaptif yanlış içerik", "Döndürmeli yanlış içerik",
                    "180° deneme", "180° doğru", "90° deneme", "90° doğru", f"Adaptif {enhancement} denemesi", f"Döndürmeli {enhancement} denemesi"])

    frames = wb.create_sheet("Baskı Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Loş sahne", "Adaptif doğru", "Döndürmeli doğru",
                   "Adaptif yanlış içerik", "Döndürmeli yanlış içerik", "Adaptif ROI CPU (ms)", "Döndürmeli ROI CPU (ms)",
                   "180° denendi", "180° doğru", "90° denendi", "90° doğru", f"Adaptif {enhancement} denendi", f"Döndürmeli {enhancement} denendi"])

    notes = wb.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    for row in [
        ("Veri", "72 video, 360 baskı geçişi ve 22.801 tam görünür baskı-kare. Karşılaştırma aynı kırpma, görünürlük ve beklenen QR baytlarıyla yapıldı. İki okuyucu yeniden çalıştırıldı. Adaptif okuyucunun kare sonuçları önceki Excel ile eşleşti."),
        *flow_notes,
        ("Açı sayaçları", "90° denemesi, yalnızca 180° bir içerik döndürmediğinde yapılır. Doğru okuma, aşamadan çıkan içeriğin beklenen QR baytlarıyla eşleşmesidir. Adaptife göre ek doğru kare, aynı kareyi döndürmesiz adaptif sürümün doğru okuyamadığı durumda sayılır."),
        ("İlk okuma", "İlk tam görünür kareden ilk doğru okumaya geçen video süresi, 30 FPS üzerinden hesaplandı. Eşleştirilmiş süre farkı, her iki yöntemin okuyabildiği geçişler arasında hesaplandı."),
        ("İşlem süresi", "Tek iş parçacığının QR bölgesi CPU süresi. Video açma ve bölge çıkarımı hariçtir. Tam kamera karesinin parlaklık kararının süresi, ilgili karedeki görünür bölgeler arasında paylaştırılmıştır."),
    ]:
        notes.append(row)

    for label in ("Tümü", *LIGHTS):
        subset = passages if label == "Tümü" else [p for p in passages if p[0][1] == label]
        for i in range(len(methods)):
            row = [label, *report_summary(subset, i)]
            overall.append(row)
            print(row, flush=True)
        row = [label, *paired(subset)]
        effects.append(row)
        print(row, flush=True)
        region_frames = [frame for _, series in subset for frame in series]
        for i, name in enumerate(("180°", "90° saat yönünde")):
            row = [label, name, *rotation_counts(region_frames, i)]
            angles.append(row)
            print(row, flush=True)

    groups = defaultdict(list)
    for ref, series in passages:
        for label, value in (("Çekim açısı (°)", ref[2]), ("Baskı", ref[4])):
            groups[(ref[1], label, value)].append((ref, series))
        before, after = score((ref, series), 0), score((ref, series), 1)
        details.append([*ref, "Okundu" if before[2] else "Okunamadı", "Okundu" if after[2] else "Okunamadı",
                        before[2], after[2], before[0], after[0], before[1], after[1], before[3], after[3],
                        *rotation_counts(series, 0)[:2], *rotation_counts(series, 1)[:2],
                        *[sum(row[6][i] for row in series) for i in range(2)]])
        for frame, context, base, new, tried, hits, attempts in series:
            frames.append([ref[5], ref[3], frame, context[0], base[0], new[0], base[1], new[1], base[2], new[2],
                           tried[0], hits[0], tried[1], hits[1], *attempts])
    for key, subset in groups.items():
        for i in range(len(methods)):
            grouped.append([*key, *report_summary(subset, i)])

    for ws in wb:
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        ws.row_dimensions[1].height = 38
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(cell.column)].width = 22
    for ws, columns, pattern in ((overall, (6, 9), "0.00%"), (grouped, (8, 11), "0.00%"),
                                 (overall, (11, 12, 13), "0.00"), (grouped, (13, 14, 15), "0.00"),
                                 (effects, (10,), "0.00"), (details, (16, 17), "0.00"), (frames, (9, 10), "0.00")):
        for column in columns:
            for cells in ws.iter_rows(min_row=2, min_col=column, max_col=column):
                cells[0].number_format = pattern
    for ws, column in ((overall, "B"), (grouped, "D"), (details, "F"), (frames, "A")):
        ws.column_dimensions[column].width = 42
    if total_cpu:
        for ws in (overall, grouped):
            for row in ws.iter_rows(min_row=2, min_col=ws.max_column, max_col=ws.max_column):
                row[0].number_format = "0.00"
    notes.column_dimensions["B"].width = 120
    for cell in list(notes["B"])[1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[cell.row].height = 48

    temporary = path.with_suffix(".tmp.xlsx")
    wb.save(temporary)
    check = load_workbook(temporary, read_only=True)
    try:
        assert check["Geçişler"].max_row == 361 and check["Baskı Kareleri"].max_row == 22802
    finally:
        check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--adaptive-reference", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    passages = measure_all(args)
    verify_reference(passages, args.adaptive_reference)
    save_workbook(args.output, passages)


if __name__ == "__main__":
    main()
