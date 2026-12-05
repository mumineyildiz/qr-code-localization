"""Compare conditional and all-lighting LIME retries after ZXing-C++ and CLAHE."""

from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shlex
import sys

import cv2 as cv
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video
from compare_rotation import paired
from compare_zxing_extra_low_light import SUMMARY, group_metrics
from compare_zxing_retinex import LIGHTS, passage_outcome
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness, scene_brightness
from qr_zxing_low_light_retries import lime_gray
from revision_qr_replay import DecoderComparators, add_time, serialize, timed


RAW = "ZXing-C++"
CLAHE = "ZXing-C++ + CLAHE"
PROPOSED = "ZXing-C++ + LIME"
DARK = "ZXing-C++ → CLAHE → loşta LIME"
ANY_LIGHT = "ZXing-C++ → CLAHE → her ışıkta LIME"
METHODS = (RAW, CLAHE, PROPOSED, DARK, ANY_LIGHT)
PAIRS = ((0, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))
NO_TIME = (0, 0)


def read_reference(path, methods, trigger_field=None):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book["QR Bölgesi Kareleri"].values
        header = next(rows)
        fields = ("doğru", "yanlış", "çıktı (hex)")
        indices = {m: [header.index(f"{m} / {f}") for f in fields] for m in methods}
        trigger_column = header.index(f"{PROPOSED} / {trigger_field}") if trigger_field else None
        reference = defaultdict(dict)
        for row in rows:
            video, order, frame = row[:3]
            history = reference[video, order]
            if frame in history:
                raise ValueError(f"Duplicate ROI in {path}: {(video, order, frame)}")
            history[frame] = {m: (row[a], row[b], json.loads(row[c])) for m, (a, b, c) in indices.items()}
            if trigger_column is not None:
                history[frame]["lime_trigger"] = row[trigger_column]
        if sum(map(len, reference.values())) != 22801:
            raise ValueError(f"Expected 22,801 reference ROI entries in {path}")
        return reference
    finally:
        book.close()


def compare_archives(method_result, name, history, key):
    if (method_result[0], method_result[1], method_result[4]) != history[name]:
        raise ValueError(f"{name} differs from historical result at {key}")


def replay(job, args, payloads, decode, clahe, history, lime_history):
    index, video, refs = job
    adjusted_refs = []
    for ref in refs:
        old = history[video, ref[3]]
        hits = [f for f, h in old.items() if h[RAW][0]]
        adjusted = list(ref)
        adjusted[10], adjusted[11], adjusted[13] = len(hits), sum(h[RAW][1] for h in old.values()), min(hits, default=None)
        adjusted_refs.append(tuple(adjusted))
    orders = iter(ref[3] for ref in refs)
    current = -1

    def context(image, num_rois):
        nonlocal current
        current += 1
        if not num_rois:
            return current, False, NO_TIME
        scene_dark, elapsed = timed(lambda: is_low_brightness(*scene_brightness(image)))
        return current, scene_dark, tuple(t / num_rois for t in elapsed)

    def measure(order, crop, half, expected, frame_context):
        frame, scene_dark, scene_time = frame_context
        key = video, order, frame
        expected_hex = expected.hex()
        raw, raw_time = timed(decode, crop)
        raw_score = serialize(raw, half, expected_hex, raw_time)
        clahe_reads, clahe_time, gray_time, roi_gate_time = [], NO_TIME, NO_TIME, NO_TIME
        lime_reads, lime_time = [], NO_TIME
        roi_dark, converged = False, None
        if not raw:
            gray, gray_time = timed(cv.cvtColor, crop, cv.COLOR_BGR2GRAY)
            clahe_reads, clahe_time = timed(lambda: decode(clahe.apply(gray)))
            if scene_dark:
                roi_dark, roi_gate_time = timed(lambda: is_low_brightness(*grayscale_brightness_metrics(gray)))
            if roi_dark or not clahe_reads:
                def enhanced_read():
                    output, solved = lime_gray(crop, gray)
                    return decode(output), solved
                (lime_reads, converged), lime_time = timed(enhanced_read)

        clahe_output = raw or clahe_reads
        clahe_total = add_time(raw_time, gray_time, clahe_time)
        base_used = not raw and roi_dark
        dark_used = not clahe_output and roi_dark
        all_used = not clahe_output
        gate_after_clahe = roi_gate_time if all_used else NO_TIME
        base_time = add_time(raw_time, scene_time, gray_time if scene_dark else NO_TIME,
                             roi_gate_time, lime_time if base_used else NO_TIME)

        clahe_score = serialize(clahe_output, half, expected_hex, clahe_total)
        base_score = serialize(raw or (lime_reads if base_used else []), half, expected_hex, base_time, base_used)
        dark_score = serialize(clahe_output or (lime_reads if dark_used else []), half, expected_hex,
                               add_time(clahe_total, scene_time, gate_after_clahe, lime_time if dark_used else NO_TIME),
                               dark_used)
        all_score = serialize(clahe_output or lime_reads, half, expected_hex,
                              add_time(clahe_total, lime_time if all_used else NO_TIME), all_used)

        ref = history[video, order].pop(frame)
        ref_lime = lime_history[video, order].pop(frame)
        compare_archives(raw_score, RAW, ref, key)
        compare_archives(clahe_score, CLAHE, ref, key)
        compare_archives(base_score, PROPOSED, ref_lime, key)
        if base_used != ref_lime["lime_trigger"]:
            raise ValueError(f"Previous LIME trigger differs from replay at {key}")
        return raw_score, clahe_score, base_score, dark_score, all_score, (roi_dark, converged, lime_time)

    passages = measure_video((index, video, adjusted_refs), dataset=args.dataset,
                             payloads=payloads, make_readers=lambda: next(orders), measure_frame=measure,
                             frame_context=context)
    for ref in refs:
        key = video, ref[3]
        if history.pop(key) or lime_history.pop(key):
            raise ValueError(f"Unmatched reference ROI keys for {key}")
    return passages


def write_workbook(args, passages, payloads):
    book = Workbook()
    main = book.active
    main.title = "Genel Karşılaştırma"
    main.append(["Yöntem", "Toplam doğru geçiş / 360", "Loş doğru geçiş / 120", "Toplam doğru kare / 22.801",
                 "Loş doğru kare / 6.531", "Yanlış içerikli kare", "LIME toplam çağrı", "LIME loş çağrı",
                 "Toplam ROI CPU (s)", "Loş ROI CPU (s)", "Toplam ROI duvar (s)", "Loş ROI duvar (s)"])
    light_sheet = book.create_sheet("Işık Koşuluna Göre")
    report_headers = [x if i != 5 else "LIME çağrısı" for i, x in enumerate(SUMMARY)]
    light_sheet.append(["Işık", "Yöntem", *report_headers, "Yakınsama sınırına ulaşamadı"])
    paired_sheet = book.create_sheet("Eşleştirilmiş Farklar")
    paired_sheet.append(["Işık", "Temel", "Karşılaştırma", "Ek geçiş", "Kayıp geçiş", "Ek kare", "Kayıp kare",
                         "Ortak geçiş", "Daha erken", "Aynı", "Daha geç", "Medyan ilk okuma farkı (ms)", "CPU farkı (s)"])

    by_print = book.create_sheet("Baskı Türü ve Açı")
    by_print.append(["Işık", "Gruplama", "Alt grup", "Yöntem", *report_headers[:10]])
    details = book.create_sheet("Baskı Geçişleri")
    details.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "Beklenen içerik (hex)",
                    "İlk görünür kare", "Son görünür kare", "Yöntem", "Doğru kare", "Yanlış kare",
                    "İlk doğru kare", "İlk doğru video süresi (ms)", "LIME çağrısı", "CPU toplamı (ms)"])
    rescues = book.create_sheet("Geçiş Kazanç ve Kayıpları")
    rescues.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "Temel", "Karşılaştırma",
                    "Değişim", "Başarılı ilk kare"])
    frames = book.create_sheet("QR Bölgesi Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Sahne loş", "ROI loş (kontrol yapıldıysa)",
                   "LIME çözücüsü yakınsadı", "LIME adımı CPU (ms)",
                   *[f"{m} / {field}" for m in METHODS for field in
                     ("doğru", "yanlış", "LIME çağrısı", "CPU (ms)", "duvar (ms)", "çıktı (hex)")]])

    groups = {}
    for light in LIGHTS:
        subset = [p for p in passages if light == "Tümü" or p[0][1] == light]
        for j, method in enumerate(METHODS):
            row = groups[light, j] = group_metrics(subset, j)
            failed_convergence = sum(r[j + 2][3] and not r[-1][1] for _, series in subset for r in series)
            light_sheet.append([light, method, *row, failed_convergence])
        for a, b in PAIRS:
            paired_sheet.append([light, METHODS[a], METHODS[b], *paired(subset, a, b),
                                 groups[light, b][8] - groups[light, a][8]])
        for field, idx in (("Baskı", 4), ("Açı", 2)):
            buckets = defaultdict(list)
            for p in subset:
                buckets[p[0][idx]].append(p)
            for key, bucket in sorted(buckets.items()):
                for j, method in enumerate(METHODS):
                    by_print.append([light, field, key, method, *group_metrics(bucket, j)[:10]])

    for j, method in enumerate(METHODS):
        all_light, dim = groups["Tümü", j], groups["Loş", j]
        values = [method, all_light[1], dim[1], all_light[3], dim[3], all_light[4],
                  all_light[5], dim[5], all_light[8], dim[8], all_light[9], dim[9]]
        main.append(values)
        print(values, flush=True)

    for ref, series in passages:
        name = ref[5]
        qr = name.split("_")[2]
        prefix = [name, ref[1], qr, ref[2], ref[3], ref[4]]
        outcomes = [passage_outcome(ref, series, j) for j in range(len(METHODS))]
        for j, (hits, latency) in enumerate(outcomes):
            records = [r[j + 2] for r in series]
            details.append([*prefix, payloads[qr], ref[6], ref[7], METHODS[j], len(hits), sum(r[1] for r in records),
                            min(hits, default=None), latency, sum(r[3] for r in records),
                            sum(r[2][0] for r in records) / 1e6])
        for a, b in PAIRS:
            before, after = outcomes[a][0], outcomes[b][0]
            if bool(before) != bool(after):
                rescues.append([*prefix, METHODS[a], METHODS[b], "Kazanım" if after else "Kayıp", min(after or before)])
        for frame, (_, scene_dark, _), *measured, diagnostic in series:
            roi_dark, converged, lime_time = diagnostic
            frames.append([name, ref[3], frame, scene_dark, roi_dark, converged, lime_time[0] / 1e6,
                           *[v for hit, wrong, costs, used, payload in measured for v in
                             (hit, wrong, used, costs[0] / 1e6, costs[1] / 1e6, json.dumps(payload))]])

    write_notes(book, args)
    format_workbook(book)
    temporary = args.output.with_suffix(".tmp.xlsx")
    book.save(temporary)
    book.close()
    check = load_workbook(temporary, read_only=True)
    try:
        if check[frames.title].max_row != 22802 or check[details.title].max_row != 1801:
            raise ValueError("Incomplete output workbook")
    finally:
        check.close()
    temporary.replace(args.output)


def write_notes(book, args):
    sheet = book.create_sheet("Yöntem")
    for row in (
        ("Alan", "Açıklama"),
        ("Kapsam", "72 video, 360 baskı geçişi ve 22.801 tam görünür QR bölgesi. Ortak ROI çıkarımı ve görünürlük. Beklenen QR baytları doğrulama kaydından alındı."),
        ("Sıra", "İlk ZXing-C++ özgün ROI üzerinde çalışır. İlk sonuç boşsa CLAHE (2,0 kırpma sınırı, 8×8 karo) ile yeniden denenir. İki aşamanın herhangi biri içerik döndüğünde LIME çağrılmaz."),
        ("Loşta LIME", "Özgün sahne ve özgün QR bölgesinin ikisi de medyan ≤80 ve P90 ≤135 ise denenir. Sahne 160 px, ROI en çok 480 px uzun kenara ölçeklenir. Çekim etiketi kararı belirlemez."),
        ("Her ışıkta LIME", "Özgün ve CLAHE okumaları boş olduğunda, parlaklık kontrolü yapılmadan LIME çağrılır. Bu koşul bütün çekim grupları için geçerlidir."),
        ("LIME girdisi", "İki yeni akışta aynı özgün renkli ROI ve ondan dönüştürülmüş gri görüntü kullanılır. LIME parametreleri ve ZXing-C++ seçenekleri önceki makale deneyininkilerle ortaktır."),
        ("Arşiv eşleşmesi", "Yalın ZXing-C++, ZXing + CLAHE ve önerilen ZXing + koşullu LIME kayıtlardaki baytlarla her karede eşleşti. Önerilen LIME çağrı bilgisi de doğrulandı."),
        ("Zaman", "Tek çalışanda CPU ve duvar süreleri yeni ölçüldü. Her ortak aşama bir kez zamanlandı ve gerektiği akışlara yazıldı. Her ışıkta LIME kolunun maliyetine loşluk kontrolü yazılmadı. CLAHE'nin gri dönüşümü sonraki aşamalarda paylaşıldı."),
        ("Zaman sınırları", "Video okuma, ROI çıkarma ve sonuç yazma hariç. Sahne loşluk süresi aynı karedeki uygun ROI'lere paylaştırıldı. İlk okuma süresi ilk tam görünür kareden itibaren 30 FPS video zamanıdır."),
        ("Yazılım", f"Python {platform.python_version()} | OpenCV {cv.__version__} | ZXing-C++ {version('zxing-cpp')} | Linux {platform.release()}"),
        ("Referanslar", f"{args.reference} | {args.clahe_reference} | {args.lime_reference} | {args.payloads}"),
        ("Komut", shlex.join([sys.executable, *sys.argv])),
    ):
        sheet.append(row)


def format_workbook(book):
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 47
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.column_dimensions[get_column_letter(cell.column)].width = 20
    for tab, cols in (("Genel Karşılaştırma", "A"), ("Işık Koşuluna Göre", "B"),
                      ("Eşleştirilmiş Farklar", "BC"), ("Baskı Türü ve Açı", "D"),
                      ("Baskı Geçişleri", "AJ"), ("Geçiş Kazanç ve Kayıpları", "AGH"), ("QR Bölgesi Kareleri", "A")):
        for col in cols:
            book[tab].column_dimensions[col].width = 48
    book["Yöntem"].column_dimensions["B"].width = 122
    for row in book["Yöntem"].iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        book["Yöntem"].row_dimensions[row[0].row].height = 43
    for row in book["Genel Karşılaştırma"].iter_rows(min_row=2, min_col=9):
        for cell in row:
            cell.number_format = "0.000"


def main():
    parser = experiment_parser(__doc__)
    parser.set_defaults(workers=1)
    parser.add_argument("--clahe-reference", required=True, type=Path)
    parser.add_argument("--lime-reference", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.workers != 1:
        parser.error("Use a new output file and one worker.")
    cv.setNumThreads(1)
    args.skip_zxing, args.wechat_models = False, None
    decoder = DecoderComparators(args)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    jobs, payloads = experiment_jobs(args, only_light=None)
    history = read_reference(args.clahe_reference, (RAW, CLAHE))
    lime_history = read_reference(args.lime_reference, (PROPOSED,), trigger_field="çağrıldı")
    passages = []
    for count, job in enumerate(jobs, 1):
        passages.extend(replay(job, args, payloads, decoder.read_zxing, clahe, history, lime_history))
        if count % 8 == 0:
            print(f"{count}/{len(jobs)} video", flush=True)
    if history or lime_history or len(jobs) != 72 or len(passages) != 360:
        raise ValueError("The experiment did not include every reference video and print.")
    if sum(len(series) for _, series in passages) != 22801:
        raise ValueError("The experiment did not include every reference ROI.")
    write_workbook(args, passages, payloads)


if __name__ == "__main__":
    main()
