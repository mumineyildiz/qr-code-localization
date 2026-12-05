"""Run independently timed reference and lazy-histogram ZXing/CLAHE/LIME readers."""

from dataclasses import dataclass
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
from compare_zxing_brightness_gate_speed import load_reference
from compare_zxing_extra_low_light import SUMMARY, group_metrics
from compare_zxing_retinex import LIGHTS, passage_outcome
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness, scene_brightness
from qr_zxing_clahe_lime_hizli import ZxingClaheLimeReader
from revision_qr_replay import DecoderComparators, add_time, serialize, timed


METHODS = ("ZXing → CLAHE → loşta LIME / mevcut", "ZXing → CLAHE → loşta LIME / hızlı")


class EagerLowLightGate:
    """Original sequence computes scene brightness for every active camera frame."""

    def __init__(self, image):
        self.scene_dark = is_low_brightness(*scene_brightness(image))

    def allows_lime(self, gray):
        return self.scene_dark and is_low_brightness(*grayscale_brightness_metrics(gray))


@dataclass
class CameraFrame:
    number: int
    region_count: int
    frame_start_cost: tuple
    lazy_scene_checked: bool = False


def measure_job(job, args, payloads, reference, expected_checks, readers):
    index, video, refs = job
    adjusted = []
    for ref in refs:
        history = reference[video, ref[3]]
        scores = {f: r[1][2] for f, r in history.items()}
        hits = [frame for frame, r in scores.items() if r[0]]
        row = list(ref)
        row[10], row[11], row[13] = len(hits), sum(r[1] for r in scores.values()), min(hits, default=None)
        adjusted.append(tuple(row))

    orders = iter(ref[3] for ref in adjusted)
    frame_number = -1
    gates = ()
    frames = {}

    def frame_context(image, region_count):
        nonlocal frame_number, gates
        frame_number += 1
        if region_count == 0:
            gates = ()
            return None
        paired = [None, None]
        for i in (frame_number % 2, 1 - frame_number % 2):
            paired[i] = timed(readers[i].start_frame, image)
        gates, costs = zip(*paired)
        frames[frame_number] = CameraFrame(frame_number, region_count, costs)
        return frames[frame_number]

    def measure(order, crop, half, expected, frame):
        outcome = [None, None]
        first = (frame.number + order) % 2
        for i in (first, 1 - first):
            result, elapsed = timed(readers[i].read_roi, crop, gates[i])
            methods_cost = add_time(elapsed, tuple(t / frame.region_count for t in frame.frame_start_cost[i]))
            outcome[i] = (serialize(result.readings, half, expected.hex(), methods_cost, result.stage == "LIME"),
                          result)
        frame.lazy_scene_checked = "scene_dark" in vars(gates[1])
        key = video, order, frame.number
        scene_dark, earlier = reference[video, order].pop(frame.number)
        if gates[0].scene_dark != scene_dark or (frame.lazy_scene_checked and gates[1].scene_dark != scene_dark):
            raise ValueError(f"Scene brightness decision differs at {key}")
        expected_score = earlier[2]
        for score, result in outcome:
            if (*score[:2], score[3], score[4]) != expected_score:
                raise ValueError(f"QR output or LIME decision differs from the archive at {key}")
            if result.lime_converged is False:
                raise ValueError(f"LIME convergence differs from the archive at {key}")
        if outcome[0][1].stage != outcome[1][1].stage:
            raise ValueError(f"The two readers stopped at different steps at {key}")
        return outcome[0][0], outcome[1][0], outcome[1][1].stage

    passages = measure_video((index, video, adjusted), dataset=args.dataset, payloads=payloads,
                             make_readers=lambda: next(orders), measure_frame=measure, frame_context=frame_context)
    for frame, observation in frames.items():
        if observation.lazy_scene_checked != ((video, frame) in expected_checks):
            raise ValueError(f"Wrong deferred scene call count at {(video, frame)}")
    for ref in refs:
        if reference.pop((video, ref[3])):
            raise ValueError(f"Unmatched ROI keys for {(video, ref[3])}")

    return passages, frames


def export(args, passages, frame_by_video, payloads):
    book = Workbook()
    overall = book.active
    overall.title = "Özet"
    overall.append(["Işık", "Yöntem", "Doğru baskı", "Değerlendirilen baskı", "Doğru kare", "Değerlendirilen ROI",
                    "Yanlış içerik", "LIME çağrısı", "Sahne kontrolü", "Toplam CPU (sn)", "Toplam duvar (sn)",
                    "ROI medyan duvar (ms)", "Kamera karesi medyan duvar (ms)", "Kamera karesi P95 duvar (ms)"])
    detailed = book.create_sheet("Zaman Dağılımları")
    detailed.append(["Işık", "Yöntem", *SUMMARY])
    printing = book.create_sheet("Baskı Geçişleri")
    printing.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "Beklenen ham bayt (hex)",
                     "Doğru kare", "İlk doğru kare", "İlk doğru okuma (video ms)", "LIME çağrısı",
                     "Mevcut CPU (ms)", "Hızlı CPU (ms)"])
    rois = book.create_sheet("QR Bölgesi Kareleri")
    rois.append(["Video", "Işık", "Baskı sırası", "Kare", "Son aşama", "Doğru içerik", "Yanlış içerik",
                 "LIME çağrısı", "Ham içerik (hex)", "Mevcut CPU (ms)", "Hızlı CPU (ms)",
                 "Mevcut duvar (ms)", "Hızlı duvar (ms)"])
    cameras = book.create_sheet("Kamera Kareleri")
    cameras.append(["Video", "Işık", "Kare", "Tam görünür ROI sayısı", "Hızlı akış sahne kontrolü",
                    "Mevcut toplam CPU (ms)", "Hızlı toplam CPU (ms)",
                    "Mevcut toplam duvar (ms)", "Hızlı toplam duvar (ms)"])

    labels = {ref[5]: ref[1] for ref, _ in passages}
    frame_times = {video: {f: [[0.0, 0.0], [0.0, 0.0]] for f in frames}
                   for video, frames in frame_by_video.items()}
    for light in LIGHTS:
        subset = [p for p in passages if light in ("Tümü", p[0][1])]
        frames = [f for v, items in frame_by_video.items() if light in ("Tümü", labels[v]) for f in items.values()]
        for i, method in enumerate(METHODS):
            s = group_metrics(subset, i)
            detailed.append([light, method, *s])
            scene_calls = len(frames) if i == 0 else sum(f.lazy_scene_checked for f in frames)
            row = [light, method, s[1], s[0], s[3], s[2], s[4], s[5], scene_calls,
                   s[8], s[9], s[15], s[23], s[25]]
            overall.append(row)
            print(row, flush=True)
    for ref, series in passages:
        name, light, angle, order, print_type = ref[5], ref[1], ref[2], ref[3], ref[4]
        qr = name.split("_")[2]
        hits, latency = passage_outcome(ref, series, 1)
        printing.append([name, light, qr, angle, order, print_type, payloads[qr],
                         len(hits), min(hits, default=None), latency, sum(r[3][3] for r in series),
                         *[sum(r[i + 2][2][0] for r in series) / 1e6 for i in (0, 1)]])
        for frame, _, old, new, stage in series:
            f = frame_times[name][frame]
            for i, result in enumerate((old, new)):
                f[i] = add_time(f[i], result[2])
            rois.append([name, light, order, frame, stage, new[0], new[1], new[3], json.dumps(new[4]),
                         old[2][0] / 1e6, new[2][0] / 1e6, old[2][1] / 1e6, new[2][1] / 1e6])

    for video, frames in frame_by_video.items():
        for frame, gate in frames.items():
            old, new = frame_times[video][frame]
            cameras.append([video, labels[video], frame, gate.region_count, gate.lazy_scene_checked,
                            old[0] / 1e6, new[0] / 1e6, old[1] / 1e6, new[1] / 1e6])

    notes = book.create_sheet("Ölçüm Yöntemi")
    for row in (
        ("Alan", "Açıklama"),
        ("Akış", "ZXing-C++ özgün ROI üzerinde çalışır. Gerekirse CLAHE (2,0, 8×8) denenir. İki okuma da boşsa ve sahne ile ROI loşsa özgün ROI'ye LIME uygulanır."),
        ("Hızlı loşluk", "160 px sahne ve en çok 480 px ROI sınırı, medyan ≤80 ve P90 ≤135 ile aynı 8 bit eşikler. 256 kutulu histogram aynı doğrusal yüzdelik hesabını kullanır. İhtiyaç yoksa sahne kontrolü yapılmaz."),
        ("Bağımsız okuma", "Her kol aynı video karesinden çıkarılmış ROI'leri ayrı ZXing, CLAHE ve LIME çağrılarıyla kendi okuyucusunda işler. Okuma sırası kare ve baskı sırasına göre dönüşümlüdür."),
        ("Süre", "Okuyucu çağrıları tek çalışanda doğrudan CPU ve duvar saatleriyle zamanlandı. Loşluk hesabı gerçek çalışma yolunda yer alır. Kare başlangıcı maliyeti ROI'lere paylaştırıldı. Video açma, kare alma, ROI çıkarımı, beklenen baytla puanlama ve Excel yazımı hariç."),
        ("Doğrulama", "Her ROI'nin ham çıktı baytları, doğruluk ve LIME çağrısı önceki deneyle eşleştirildi. Hızlı sürümün sahne kontrolü fiilen yaptığı kareler yeniden doğrulandı."),
        ("İlk doğru okuma", "İlk tam görünür kareden ilk doğru kareye nominal 30 FPS video zamanıdır."),
        ("Ortam", f"{next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')), platform.machine())} | Python {platform.python_version()} | OpenCV {cv.__version__} | Linux {platform.release()}"),
        ("Komut", shlex.join([sys.executable, *sys.argv])),
        ("Kaynak", str(args.prior)),
    ):
        notes.append(row)
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 43
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            sheet.column_dimensions[get_column_letter(cell.column)].width = 21
    for sheet in (overall, detailed):
        sheet.column_dimensions["B"].width = 43
    for sheet in (printing, rois, cameras):
        sheet.column_dimensions["A"].width = 46
    notes.column_dimensions["B"].width = 123
    for row in notes.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[row[0].row].height = 45
    for row in overall.iter_rows(min_row=2, min_col=10):
        for cell in row:
            cell.number_format = "0.000"
    temp = args.output.with_suffix(".tmp.xlsx")
    book.save(temp)
    book.close()
    check = load_workbook(temp, read_only=True)
    try:
        assert check[rois.title].max_row == 22802
        assert check[cameras.title].max_row == 15112
        assert check[printing.title].max_row == 361
    finally:
        check.close()
    temp.replace(args.output)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.set_defaults(workers=1)
    args = parser.parse_args()
    if args.output.exists() or args.workers != 1:
        parser.error("Use a new output file and one worker.")
    cv.setNumThreads(1)
    args.skip_zxing, args.wechat_models = False, None
    decode = DecoderComparators(args).read_zxing
    readers = ZxingClaheLimeReader(decode, EagerLowLightGate), ZxingClaheLimeReader(decode)
    reference, expected_checks = load_reference(args.prior)
    jobs, payloads = experiment_jobs(args, only_light=None)
    all_passages, by_video = [], {}
    for progress, job in enumerate(jobs, 1):
        passages, frames = measure_job(job, args, payloads, reference, expected_checks, readers)
        all_passages.extend(passages)
        by_video[job[1]] = frames
        if progress % 8 == 0:
            print(f"{progress}/{len(jobs)} video", flush=True)
    assert not reference and len(jobs) == 72 and len(all_passages) == 360
    assert sum(len(series) for _, series in all_passages) == 22801
    export(args, all_passages, by_video, payloads)


if __name__ == "__main__":
    main()
