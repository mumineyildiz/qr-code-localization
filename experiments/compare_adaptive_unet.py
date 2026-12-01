"""Compare scene-gated Retinex/U-Net with Pyzbar V2 on all 72 annotated videos."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from time import thread_time

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_reader, measure_video, median, score, summarize
from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_kod_asil_okuma_v2_adaptif_unet import AdaptiveUNetReader, scene_brightness
from qr_pyzbar_region_retry import RegionDetector
from qr_video_isik_tahmini import is_low_brightness


METHODS = ("Pyzbar V2", "Adaptif Retinex + U-Net")
SUMMARY = ["Yöntem", "Geçiş", "Doğru geçiş", "Okunamayan geçiş", "Geçiş başarısı", "Baskı-kare",
           "Doğru kare", "Doğru kare oranı", "Yanlış içerikli kare", "Medyan ilk okuma (ms)",
           "Medyan ROI CPU (ms)", "p95 ROI CPU (ms)", "U-Net denenen kare"]


def make_readers():
    baseline = PyzbarReader()
    baseline.detector = RegionDetector(baseline.detector)
    return baseline, AdaptiveUNetReader(model_threads=1)


def measure_frame(readers, image, half, payload, context):
    median, p90, dark, gate_ms, regions = context
    baseline, adaptive = readers
    before = adaptive.attempts
    base = measure_reader(baseline, image, half, payload)
    hit, wrong, elapsed, recovered = measure_reader(adaptive, image, half, payload, scene_dark=dark)
    attempted = adaptive.attempts > before
    if (attempted and not dark) or (hit and not base[0] and not recovered):
        raise AssertionError("Adaptive read without a qualifying scene or retry")
    # The classifier runs once per original frame, even when several ROIs are visible together.
    return base, (hit, wrong, elapsed + gate_ms / regions, recovered), attempted


def measure_one_video(job, *, dataset, payloads):
    camera_frames = []

    def prepare_frame(image, regions):
        start = thread_time()
        mid, p90 = scene_brightness(image)
        dark = is_low_brightness(mid, p90)
        elapsed = (thread_time() - start) * 1000
        camera_frames.append((mid, p90, dark, elapsed))
        return mid, p90, dark, elapsed, regions

    passages = measure_video(job, dataset=dataset, payloads=payloads, make_readers=make_readers,
                             measure_frame=measure_frame, frame_context=prepare_frame)
    return passages, camera_frames


def summary(passages, i):
    attempts = sum(frame[4] for _, series in passages for frame in series) if i else None
    return [*summarize(passages, i, METHODS), attempts]


def paired(passages):
    old = [score(p, 0) for p in passages]
    new = [score(p, 1) for p in passages]
    added = sum(a[0] is None and b[0] is not None for a, b in zip(old, new))
    deltas = [b[1] - a[1] for a, b in zip(old, new) if a[1] is not None and b[1] is not None]
    return [added, len(deltas), sum(d < 0 for d in deltas), sum(d == 0 for d in deltas),
            sum(d > 0 for d in deltas), median(deltas)]


def save_workbook(path, results):
    passages = [passage for _, data in results for passage in data[0]]
    total_regions = sum(len(series) for _, series in passages)
    wb = Workbook()
    overview = wb.active
    overview.title = "Işık Koşuluna Göre"
    overview.append(["Çekim koşulu", *SUMMARY])
    effects = wb.create_sheet("Eşleştirilmiş Fark")
    effects.append(["Çekim koşulu", "Yeni okunan geçiş", "Ortak okunan", "Erken ilk okuma", "Aynı ilk okuma",
                    "Geç ilk okuma", "Medyan süre farkı (ms)"])
    capture = wb.create_sheet("Işık Tespiti")
    capture.append(["Çekim koşulu", "Video", "Video karesi", "Loş tahmin edilen kare", "Loş tahmin oranı",
                    "Parlaklık medyanı", "Medyan P90", "Medyan ışık kararı CPU (ms)"])
    grouped = wb.create_sheet("Baskı ve Açı")
    grouped.append(["Çekim koşulu", "Gruplama", "Değer", *SUMMARY])
    details = wb.create_sheet("Geçişler")
    details.append(["QR", "Işık", "Açı (°)", "Baskı sırası", "Baskı koşulu", "Video", "İlk tam görünür kare",
                    "Son tam görünür kare", "Baskı-kare", "V2 sonucu", "Adaptif sonuç", "V2 doğru kare",
                    "Adaptif doğru kare", "V2 ilk doğru kare", "Adaptif ilk doğru kare", "V2 ilk okuma (ms)",
                    "Adaptif ilk okuma (ms)", "V2 yanlış içerik", "Adaptif yanlış içerik", "U-Net denenen kare"])
    frames = wb.create_sheet("Baskı Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Loş sahne", "Sahne medyanı", "Sahne P90", "U-Net denendi",
                   "V2 doğru", "Adaptif doğru", "V2 yanlış içerik", "Adaptif yanlış içerik",
                   "V2 ROI CPU (ms)", "Adaptif ROI CPU (ms)"])
    notes = wb.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])

    lights = ("Aydınlık", "Loş", "Parlak ışık")
    for label in ("Tümü", *lights):
        subset = passages if label == "Tümü" else [p for p in passages if p[0][1] == label]
        for i in range(len(METHODS)):
            row = [label, *summary(subset, i)]
            overview.append(row)
            print(row, flush=True)
        effect = [label, *paired(subset)]
        effects.append(effect)
        print(effect, flush=True)

    groups = defaultdict(list)
    for ref, series in passages:
        for field, value in (("Açı (°)", ref[2]), ("Baskı", ref[4])):
            groups[(ref[1], field, value)].append((ref, series))
        before, after = score((ref, series), 0), score((ref, series), 1)
        details.append([*ref, "Okundu" if before[2] else "Okunamadı", "Okundu" if after[2] else "Okunamadı",
                        before[2], after[2], before[0], after[0], before[1], after[1], before[3], after[3],
                        sum(f[4] for f in series)])
        for frame_index, context, base, new, attempted in series:
            mid, p90, dark, _, _ = context
            frames.append([ref[5], ref[3], frame_index, dark, mid, p90, attempted,
                           base[0], new[0], base[1], new[1], base[2], new[2]])
    for group, subset in groups.items():
        for i in range(len(METHODS)):
            grouped.append([*group, *summary(subset, i)])

    def light_row(label, name, scene_frames):
        count = len(scene_frames)
        dark = sum(f[2] for f in scene_frames)
        return [label, name, count, dark, dark / count,
                median([f[0] for f in scene_frames]), median([f[1] for f in scene_frames]),
                median([f[3] for f in scene_frames])]

    for label in lights:
        scene_data = [f for _, (ps, scene) in results if ps[0][0][1] == label for f in scene]
        row = light_row(label, "Tümü", scene_data)
        capture.append(row)
        print(row, flush=True)
    for name, (ps, scene) in results:
        capture.append(light_row(ps[0][0][1], name, scene))

    for note in [
        ("Deney", "72 video, 360 baskı geçişi ve önceki deneyle aynı görünür QR bölgeleri. Kameranın orijinal kareleri sırayla işlendi. QR doğruluğu her baskı bölgesinde bilinen QR baytlarına göre ölçüldü. Çekim etiketleri rapor tablolarını oluşturmak için kullanıldı."),
        ("Sahne kararı", "Tam kamera karesinden uzun kenarı en çok 160 piksel olan bir önizleme çıkarıldı. Gri medyan ≤80 ve P90 ≤135 ise sahne loş kabul edildi. Her orijinal kare için tek karar hesaplandı."),
        ("U-Net koşulu", "V2 sonuç vermediğinde ve tam sahne loşsa daha önce LOL-v1 ile eğitilen Retinex/U-Net denendi. Baskı bölgesiyle çalışıldığında bölgenin parlaklığı da aynı eşikleri sağlamalıdır."),
        ("Başarı", "En az bir karede doğru QR içeriği bir baskı geçişini başarılı saydırır. İlk tam görünür kareden itibaren ilk doğru okumaya kadar süre 30 FPS ile hesaplandı."),
        ("İşlem ölçümü", "Tek iş parçacığı CPU süresi, video açma ve ROI çıkarma süresi hariç. Adaptif ROI süresi, her kamera karesindeki sahne kararının işlem yükünü görünür ROI sayısına bölerek içerir. Tam kare kamera FPS ölçümü değildir."),
    ]:
        notes.append(note)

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
    for ws, columns, code in ((overview, (6, 9), "0.00%"), (grouped, (8, 11), "0.00%"),
                              (capture, (5,), "0.00%"), (overview, (11, 12, 13), "0.00"),
                              (grouped, (13, 14, 15), "0.00"), (capture, (6, 7, 8), "0.00"),
                              (effects, (7,), "0.00"), (details, (16, 17), "0.00"),
                              (frames, (5, 6, 12, 13), "0.00")):
        for col in columns:
            for row in ws.iter_rows(min_row=2, min_col=col, max_col=col):
                row[0].number_format = code
    for ws, column in ((overview, "B"), (capture, "B"), (grouped, "D"), (details, "F"), (frames, "A")):
        ws.column_dimensions[column].width = 40
    notes.column_dimensions["B"].width = 120
    for cell in list(notes["B"])[1:]:
        notes.row_dimensions[cell.row].height = 48
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    temporary = path.with_suffix(".tmp.xlsx")
    wb.save(temporary)
    check = load_workbook(temporary, read_only=True)
    assert check["Geçişler"].max_row == 361 and check["Baskı Kareleri"].max_row == total_regions + 1
    check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new --output and positive --workers")
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    measure = partial(measure_one_video, dataset=args.dataset, payloads=payloads)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(measure, job): job for job in jobs}
        for future in as_completed(pending):
            index, name, _ = pending[future]
            data = future.result()
            results[index] = name, data
            print(f"{len(results)}/{len(jobs)} {name}: {len(data[1])} frames, {len(data[0])} passages", flush=True)
    assert sum(len(record[1][0]) for record in results.values()) == 360
    save_workbook(args.output, [results[index] for index in sorted(results)])


if __name__ == "__main__":
    main()
