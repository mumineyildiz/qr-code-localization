"""Replay identical QR regions with three independent low-brightness ZXing-C++ retries."""

from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import sys

import cv2 as cv
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import torch

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video
from compare_rotation import paired
from compare_zxing_retinex import LIGHTS, passage_outcome
from qr_retinex_unet import enhance_gray, load_model
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness, scene_brightness
from qr_zxing_low_light_retries import MIN_FRAMES, ModuleHistory, decode_modules, lime_gray, sauvola
from revision_qr_replay import DecoderComparators, add_time, rectified_quads, serialize, timed
from revision_qr_report import Group, PERCENTILES, describe


RAW = "ZXing-C++"
OLD = "ZXing-C++ → CLAHE → loşta Retinex"
RETRIES = ("Sauvola", "Çok kareli modül", "LIME")
METHODS = (RAW, *(f"{RAW} + {r}" for r in RETRIES), OLD, *(f"{OLD} + {r}" for r in RETRIES))
PAIRS = tuple((baseline, baseline + n) for baseline in (0, 4) for n in (1, 2, 3))
EMPTY_TIME = (0, 0)


def read_prior(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book["QR Bölgesi Kareleri"].values
        header = next(rows)
        columns = [[header.index(f"{method} / {field}") for field in ("doğru", "yanlış", "Retinex", "çıktı (hex)")]
                   for method in (RAW, OLD)]
        result = {}
        for row in rows:
            key = row[:3]
            if key in result:
                raise ValueError(f"Duplicate historical ROI: {key}")
            result[key] = tuple((*[row[i] for i in fields[:3]], json.loads(row[fields[-1]])) for fields in columns)
        if len(result) != 22801:
            raise ValueError("Expected 22,801 historical ROI keys")
        return result
    finally:
        book.close()


def calibrate_grid_sizes(jobs, dataset, payloads, zxing):
    dimensions = {}
    for index, name, _ in jobs:
        if "_Aydınlık_180" not in name:
            continue
        qr_id = name.split("_")[2]
        expected = bytes.fromhex(payloads[qr_id])
        capture = cv.VideoCapture(str(dataset / "videos" / f"{index:02d}.mp4"))
        try:
            for frame in range(30):
                ok, image = capture.read()
                if not ok:
                    break
                symbols = zxing.read_barcodes(image, formats=zxing.BarcodeFormat.QRCode)
                valid = [int(s.extra["Version"]) for s in symbols if s.bytes == expected]
                if valid:
                    if len(set(valid)) != 1:
                        raise ValueError(f"Conflicting versions for {qr_id}")
                    dimensions[qr_id] = (17 + 4 * valid[0], name, frame)
                    break
        finally:
            capture.release()
    if set(dimensions) != set(payloads):
        raise ValueError(f"Missing independently calibrated grid size: {sorted(set(payloads) - set(dimensions))}")
    return dimensions


def check_prior(key, reference, raw, combined):
    for name, old, new in zip((RAW, OLD), reference, (raw, combined)):
        actual = (new[0], new[1], new[3], new[4])
        if old != actual:
            raise ValueError(f"Prior result differs at {key}, {name}: {old!r} != {actual!r}")


def measure_case(job, args, payloads, decode, clahe, model, previous, dimensions):
    index, name, refs = job
    quads = rectified_quads(args.dataset, index)
    previous_by_print = defaultdict(dict)
    for (video, order, frame), reference in previous.items():
        if video == name:
            previous_by_print[order][frame] = reference
    adjusted = []
    for ref in refs:
        old = previous_by_print[ref[3]]
        hit_frames = [f for f, results in old.items() if results[0][0]]
        row = list(ref)
        row[10], row[11], row[13] = len(hit_frames), sum(r[0][1] for r in old.values()), min(hit_frames, default=None)
        adjusted.append(tuple(row))

    qr_id = name.split("_")[2]
    readers = iter((j, ref[3], ModuleHistory(dimensions[qr_id][0])) for j, ref in enumerate(adjusted))
    current = -1

    def frame_context(image, regions):
        nonlocal current
        current += 1
        if not regions:
            return current, False, EMPTY_TIME
        dark, duration = timed(lambda: is_low_brightness(*scene_brightness(image)))
        return current, dark, tuple(t / regions for t in duration)

    def measure_roi(reader, crop, half, expected, context):
        slot, order, history = reader
        frame, scene_dark, scene_time = context
        expected_hex = expected.hex()

        def quad_at(source_frame):
            quad = quads[slot, source_frame]
            center = np.rint(quad.mean(axis=0)).astype(int)
            return np.ascontiguousarray(quad - center + half, dtype=np.float32)

        raw, raw_time = timed(decode, crop)
        raw_result = serialize(raw, half, expected_hex, raw_time)
        clahe_reads, clahe_time = [], EMPTY_TIME
        if not raw:
            clahe_reads, clahe_time = timed(lambda: decode(clahe.apply(cv.cvtColor(crop, cv.COLOR_BGR2GRAY))))

        candidate_time = EMPTY_TIME
        if scene_dark:
            _, candidate_time = timed(history.remember, frame, crop)
        old_reads = raw or clahe_reads
        old_time = add_time(raw_time, clahe_time, scene_time)
        retinex_used = False
        roi_dark, gate_time, gray = False, EMPTY_TIME, None
        if scene_dark and not raw:
            gray, gray_time = timed(cv.cvtColor, crop, cv.COLOR_BGR2GRAY)
            roi_dark, metrics_time = timed(lambda: is_low_brightness(*grayscale_brightness_metrics(gray)))
            gate_time = add_time(gray_time, metrics_time)
            if not old_reads:
                old_time = add_time(old_time, gate_time)
                if roi_dark:
                    retinex_used = True
                    old_reads, elapsed = timed(lambda: decode(enhance_gray(model, crop)))
                    old_time = add_time(old_time, elapsed)
        combined = serialize(old_reads, half, expected_hex, old_time, retinex_used)
        check_prior((name, order, frame), previous.pop((name, order, frame)), raw_result, combined)

        tries = [([], EMPTY_TIME, False) for _ in RETRIES]
        solver_ok, source_frames, one_frame = None, [], None
        if roi_dark:
            sauvola_reads, elapsed = timed(lambda: decode(sauvola(gray)))
            tries[0] = sauvola_reads, elapsed, True

            if len(history.frames) >= MIN_FRAMES:
                (votes, current_votes, source_frames, quad), prepare_time = timed(history.retry, quad_at)
                duration = prepare_time
                module_reads = []
                if len(source_frames) >= MIN_FRAMES:
                    module_reads, read_time = timed(decode_modules, decode, votes, quad)
                    duration = add_time(duration, read_time)
                    control_reads, control_time = timed(decode_modules, decode, current_votes, quad)
                    one_frame = serialize(control_reads, half, expected_hex, control_time)
                tries[1] = module_reads, duration, len(source_frames) >= MIN_FRAMES

            def read_lime():
                enhanced, converged = lime_gray(crop, gray)
                return decode(enhanced), converged

            (lime_reads, solver_ok), elapsed = timed(read_lime)
            # Each fallback works from the original ROI and shares only the brightness gate.
            tries[2] = lime_reads, elapsed, True

        def variants(previous_reads, base_time, gate_cost):
            for technique, (reads, times, invoked) in enumerate(tries):
                # Temporal state is maintained in dark scenes before the current decode outcome is known.
                memory = candidate_time if technique == 1 else EMPTY_TIME
                elapsed = add_time(base_time, memory, gate_cost)
                if not previous_reads:
                    elapsed = add_time(elapsed, times)
                yield serialize(previous_reads or reads, half, expected_hex, elapsed, invoked and not previous_reads)

        raw_variants = variants(raw, add_time(raw_time, scene_time), gate_time)
        old_variants = variants(old_reads, old_time, EMPTY_TIME)
        return raw_result, *raw_variants, combined, *old_variants, (
            roi_dark, retinex_used, solver_ok, source_frames, one_frame, bool(old_reads))

    return measure_video((index, name, adjusted), dataset=args.dataset, payloads=payloads,
                         make_readers=lambda: next(readers), measure_frame=measure_roi, frame_context=frame_context)


def group_metrics(subset, method):
    group = Group()
    for ref, series in subset:
        hits, latency = passage_outcome(ref, series, method)
        group.passage[ref[5], ref[3]] = {"hits": hits, "latency": latency}
        for frame, _, *scores, diagnostic in series:
            group.register(ref[5], frame, scores[method])
    latency = [p["latency"] for p in group.passage.values() if p["latency"] is not None]
    return [len(subset), len(latency), len(group.roi[0]), group.correct, group.wrong, group.triggered,
            float(np.median(latency)) if latency else None, float(np.percentile(latency, 90)) if latency else None,
            sum(group.roi[0]) / 1e9, sum(group.roi[1]) / 1e9,
            *[v for data in (*group.roi, *map(list, zip(*group.camera.values()))) for v in describe(data, 1e6)]]


SUMMARY = ["Geçiş", "Doğru geçiş", "ROI", "Doğru kare", "Yanlış içerikli kare", "Ek yöntem çağrısı",
           "İlk okuma medyan (video ms)", "İlk okuma P90 (video ms)", "CPU (s)", "Duvar (s)",
           *[f"{clock} {p} (ms)" for clock in ("ROI CPU", "ROI duvar", "Kamera karesi CPU", "Kamera karesi duvar")
             for p in PERCENTILES]]


def write_workbook(args, passages, payloads, dimensions, actual_run):
    book = Workbook()
    overview = book.active
    overview.title = "Genel Karşılaştırma"
    overview.append(["Yöntem", "Toplam doğru geçiş", "Loşta doğru geçiş", "Toplam doğru kare", "Loşta doğru kare",
                     "Toplam yanlış içerikli kare", "Loşta yanlış içerikli kare", "Toplam CPU (s)", "Loşta CPU (s)",
                     "Loşta ek CPU (s)", "Loşta ek yöntem çağrısı", "Loşta ilk okuma medyan (video ms)"])
    lights = book.create_sheet("Işık Koşuluna Göre")
    lights.append(["Işık", "Yöntem", *SUMMARY])
    differences = book.create_sheet("Eşleştirilmiş Farklar")
    differences.append(["Işık", "Temel", "Karşılaştırma", "Ek geçiş", "Kayıp geçiş", "Ek kare", "Kayıp kare",
                        "Ortak doğru geçiş", "Daha erken", "Aynı", "Daha geç", "İlk okuma medyan farkı (ms)"])
    print_types = book.create_sheet("Baskı Türü ve Açı")
    print_types.append(["Işık", "Gruplama", "Alt grup", "Yöntem", "Geçiş", "Doğru geçiş", "ROI", "Doğru kare",
                        "Yanlış içerikli kare"])
    details = book.create_sheet("Baskı Geçişleri")
    details.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "Yöntem", "İlk tam görünür kare",
                    "Beklenen içerik (hex)", "Doğru kare", "İlk doğru kare", "İlk doğru okuma (video ms)",
                    "Ek yöntem çağrısı"])
    frames = book.create_sheet("QR Bölgesi Kareleri")
    metrics = ("doğru", "yanlış", "çağrıldı", "CPU (ms)", "duvar (ms)", "çıktı (hex)")
    frames.append(["Video", "Baskı sırası", "Kare", "Sahne loş", "Loş bölge (özgün çözüm boş)",
                   "Eski akış Retinex çağrısı", "LIME çözücü yakınsadı", "Hizalamada kullanılan kareler",
                   "Aynı ızgarada tek kare doğru", "Aynı ızgarada tek kare yanlış", "Eski akış içerik üretti",
                   *[f"{name} / {m}" for name in METHODS for m in metrics]])
    rescues = book.create_sheet("Kazanılan Geçişler")
    rescues.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "Temel", "Yöntem",
                    "İlk doğru kare", "İlk doğru okuma (video ms)", "Doğru kare"])
    geometry = book.create_sheet("Modül ve LIME Kontrolü")
    geometry.append(["Işık", "Hazır 3–5 kare ile modül denemesi", "Tek kare modül doğru",
                     "Çok kare modül doğru", "Yalnız çok kare doğru", "Yalnız tek kare doğru",
                     "Her ikisi doğru", "LIME çağrısı", "LIME yakınsama sınırı karşılanmadı"])

    scopes = {light: [p for p in passages if light == "Tümü" or p[0][1] == light] for light in LIGHTS}
    totals = {}
    for light, subset in scopes.items():
        if not subset:
            continue
        for i, method in enumerate(METHODS):
            totals[light, i] = result = group_metrics(subset, i)
            lights.append([light, method, *result])
        for a, b in PAIRS:
            differences.append([light, METHODS[a], METHODS[b], *paired(subset, a, b)])
        checks = [row[-1] for _, series in subset for row in series]
        controls = [(row[-1][4][0], row[4][0]) for _, series in subset for row in series if row[-1][4] is not None]
        lime_calls = [r[2] for r in checks if r[2] is not None]
        geometry.append([light, len(controls), sum(a for a, _ in controls), sum(b for _, b in controls),
                         sum(b and not a for a, b in controls), sum(a and not b for a, b in controls),
                         sum(a and b for a, b in controls), len(lime_calls), lime_calls.count(False)])
        for label, index in (("Baskı", 4), ("Açı", 2)):
            subgroups = defaultdict(list)
            for p in subset:
                subgroups[p[0][index]].append(p)
            for key, records in sorted(subgroups.items()):
                for i, method in enumerate(METHODS):
                    print_types.append([light, label, key, method, *group_metrics(records, i)[:5]])

    for i, method in enumerate(METHODS):
        overall, dim = totals["Tümü", i], totals["Loş", i]
        base_dim = totals["Loş", 0 if i < 4 else 4]
        extra = 0 if i in (0, 4) else dim[8] - base_dim[8]
        overview.append([method, overall[1], dim[1], overall[3], dim[3], overall[4], dim[4],
                         overall[8], dim[8], extra, dim[5], dim[6]])
        print(method, "all/dim pass", overall[1], dim[1], "all/dim frame", overall[3], dim[3],
              "CPU(s)", round(overall[8], 3), round(dim[8], 3), flush=True)

    for ref, series in passages:
        video = ref[5]
        qr = video.split("_")[2]
        prefix = [video, ref[1], qr, ref[2], ref[3], ref[4]]
        outcomes = [passage_outcome(ref, series, i) for i in range(len(METHODS))]
        for i, method in enumerate(METHODS):
            hits, latency = outcomes[i]
            count = sum(row[i + 2][3] for row in series)
            details.append([*prefix, method, ref[6], payloads[qr], len(hits), min(hits, default=None), latency, count])
        for a, b in PAIRS:
            hits, latency = outcomes[b]
            if hits and not outcomes[a][0]:
                rescues.append([*prefix, METHODS[a], METHODS[b], min(hits), latency, len(hits)])
        for frame, (_, scene_dark, _), *results, diagnostic in series:
            roi_dark, retinex, solver_ok, source_frames, control, old_reads = diagnostic
            values = [value for hit, wrong, duration, trial, symbols in results
                      for value in (hit, wrong, trial, duration[0] / 1e6, duration[1] / 1e6, json.dumps(symbols))]
            frames.append([video, ref[3], frame, scene_dark, roi_dark, retinex, solver_ok,
                           json.dumps(source_frames), *(control[:2] if control else (None, None)), old_reads, *values])

    write_notes(book, args, actual_run, dimensions)
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 46
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.column_dimensions[get_column_letter(cell.column)].width = 21
    for title, columns in (("Genel Karşılaştırma", "A"), ("Işık Koşuluna Göre", "B"), ("Eşleştirilmiş Farklar", "BC"),
                           ("Baskı Türü ve Açı", "D"), ("Baskı Geçişleri", "AG"), ("QR Bölgesi Kareleri", "A"),
                           ("Kazanılan Geçişler", "AGH")):
        for column in columns:
            book[title].column_dimensions[column].width = 53
    for row in overview.iter_rows(min_row=2, min_col=8, max_col=12):
        for cell in row:
            cell.number_format = "0.000"

    temporary = args.output.with_suffix(".tmp.xlsx")
    book.save(temporary)
    book.close()
    check = load_workbook(temporary, read_only=True)
    try:
        assert check["Baskı Geçişleri"].max_row == len(passages) * len(METHODS) + 1
        assert check["QR Bölgesi Kareleri"].max_row == sum(len(series) for _, series in passages) + 1
    finally:
        check.close()
    temporary.replace(args.output)


def write_notes(book, args, actual_run, dimensions):
    notes = book.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    for row in (
        ("Kapsam", f"{actual_run} video. Referans ROI ve tam görünürlük kuralları tekrar kullanıldı. Özgün ZXing ve ZXing → CLAHE → loşta Retinex sonuçları, tetiklemeleri ve ham baytları önceki Excel ile kare bazında karşılaştırıldı."),
        ("Karşılaştırma", "Her ek yöntem iki ayrı temel akışa bağımsız eklenir. Temel akış herhangi bir içerik bulununca durur. Ek yöntem yalnız temel akış boşsa ve görüntüden ölçülen loşluk koşulu sağlanırsa denenir."),
        ("Loşluk", "Sahne ve özgün ROI birlikte medyan ≤80 ve P90 ≤135. Sahne 160 px, ROI en çok 480 px uzun kenar. Çekim etiketi yöntemleri tetiklemez. Özgün ROI önceki yedek adımlardan bağımsız olarak kullanılır."),
        ("Sauvola", "31×31 pencere, k=0,20, R=128, REFLECT_101 sınırı. Yerel ortalama ve standart sapma ile eşikleme. https://doi.org/10.1016/S0031-3203(99)00055-2"),
        ("LIME", "RGB maksimumu, en çok 64 px uzun kenarda Guo vd. ağırlık stratejisi III ve hızlandırılmış çözüm. α=0,15, σ=2, ε=0,05, γ=0,8. Jacobi önkoşullu CG, en çok 300 adım, göreli artık hedefi 1e-4. Çözüm sınırı ayrıca kayıtlı. BM3D kapalı. https://doi.org/10.1109/TIP.2016.2639450"),
        ("Çok kareli modül", "Yalnız aynı fiziksel baskının güncel ve önceki en çok dört ardışık ROI’si. Referans dörtgenleri ve kare dönüşümleri ile doğrultma. Faz korelasyonu ile artık öteleme, yanıt ≥0,15 ve sapma ≤0,65 modül. En az üç geçerli kare."),
        ("Modül oyu", "Modül başına 6 piksel. Yerel siyah ve beyaz tahminiyle normalize edilen işaretli değerler kontrastla ağırlanıp modül merkezlerinde toplanır. Yeniden çizilen QR dört modül beyaz kenarla aynı ZXing çözücüsüne verilir."),
        ("Geometri kontrolü", "En az üç kare hizalandığı her denemede sadece güncel karenin modül oyu da ayrı çözüldü. Bu kontrolün maliyeti ana yöntemlere yazılmadı. Modül kolu önceden anotasyonlu köşe ve takip bilgisine dayalı çevrimdışı bir uyarlamadır."),
        ("Modül boyutu kalibrasyonu", "Her QR için yalnız aydınlık 180° kalibrasyon videosundan ölçülen QR versiyonu/boyutu kullanıldı. Beklenen içerik yalnız eşleşme doğrulaması için kullanıldı. Çıktıya beklenen içerik veya şablon modülü enjekte edilmedi."),
        ("ZXing-C++", "QR Code, LocalAverage, HRI, rotate/downscale/invert açık, pure/denoise/return_errors kapalı. Kör çıktı Barcode.bytes üzerinden aynı merkez ve bayt kuralıyla puanlandı."),
        ("İlk okuma", "İlk tam görünür kare ile ilk doğru çıktı arasındaki video zamanı, 30 FPS. Başarı en az bir karede beklenen baytların eşleşmesi. Kamera karesi toplamı görünür ROI sürelerinin toplamıdır."),
        ("Ölçüm", "Tek çalışan, ölçülen CPU ve duvar aşama sürelerinin toplamı. Video girişi, ortak ROI kırpma, referans dörtgen dizisinin hazırlanması, kalibrasyon, model yükleme, değerlendirme ve Excel kaydı hariç. Modül hizalama, geçmiş tutma, ön işleme ve çözme dahil."),
        ("Donanım ve sürümler", f"{cpu} | {platform.platform()} | Python {platform.python_version()} | "
         f"OpenCV {cv.__version__} | zxing-cpp {version('zxing-cpp')} | PyTorch {torch.__version__} | "
         f"NumPy {np.__version__} | {Path('/proc/meminfo').read_text().splitlines()[0]}"),
        ("Çalıştırma", shlex.join([sys.executable, *sys.argv])),
        ("Kaynaklar", f"Görünürlük: {args.reference} | Önceki çıktı: {args.prior} | Beklenen baytlar: {args.payloads} | Video ve köşeler: {args.dataset}"),
    ):
        notes.append(row)
    notes.column_dimensions["B"].width = 120
    for row in notes.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[row[0].row].height = 48
    calibration = book.create_sheet("Modül Boyutu")
    calibration.append(["QR", "Modül sayısı", "QR sürümü", "Kalibrasyon videosu", "Kare"])
    for qr, (size, video, frame) in dimensions.items():
        calibration.append([qr, size, (size - 17) // 4, video, frame])


def main():
    parser = experiment_parser(__doc__)
    parser.set_defaults(workers=1)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--pilot", type=int, help="Run this many low-light videos for a smoke check.")
    args = parser.parse_args()
    if args.output.exists() or args.workers != 1 or args.pilot is not None and not 1 <= args.pilot <= 24:
        parser.error("Use a new output, one worker, and a pilot size from 1 to 24.")
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.skip_zxing, args.wechat_models = False, None
    decoder, model = DecoderComparators(args), load_model()
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    dimensions = calibrate_grid_sizes(jobs, args.dataset, payloads, decoder.zxing)
    previous = read_prior(args.prior)
    if args.pilot is not None:
        jobs = [j for j in jobs if j[2][0][1] == "Loş"][:args.pilot]
        names = {j[1] for j in jobs}
        previous = {key: row for key, row in previous.items() if key[0] in names}
    print("Grid sizes", {key: item[0] for key, item in dimensions.items()}, flush=True)
    expected_rois = len(previous)
    passages = []
    for progress, job in enumerate(jobs, 1):
        passages.extend(measure_case(job, args, payloads, decoder.read_zxing, clahe, model, previous, dimensions))
        if progress % 6 == 0 or progress == len(jobs):
            print(f"{progress}/{len(jobs)} video", flush=True)
    assert not previous
    assert len(passages) == len(jobs) * 5 and sum(len(series) for _, series in passages) == expected_rois
    write_workbook(args, passages, payloads, dimensions, len(jobs))


if __name__ == "__main__":
    main()
