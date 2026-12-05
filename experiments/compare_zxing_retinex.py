"""Compare ZXing-C++ with a low-light Retinex retry on the original 72 videos."""

from collections import defaultdict
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import platform

import cv2 as cv
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import torch

from compare_chen_low_light import FPS, experiment_jobs, experiment_parser, measure_video
from qr_retinex_unet import enhance_gray, load_model
from qr_video_isik_tahmini import grayscale_brightness_metrics, is_low_brightness, scene_brightness
from revision_qr_replay import DecoderComparators, add_time, serialize, timed
from revision_qr_report import PERCENTILES, describe


METHODS = ("ZXing-C++", "ZXing-C++ → loşta Retinex → ZXing-C++")
LIGHTS = ("Tümü", "Aydınlık", "Loş", "Parlak ışık")


def read_retinex_retry(decode, model, crop, *, scene_dark):
    if not scene_dark:
        return [], False
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    if not is_low_brightness(*grayscale_brightness_metrics(gray)):
        return [], False
    return decode(enhance_gray(model, crop)), True


def measure_one_video(job, *, args, payloads, decoder, model):
    index, video, references = job
    archive = args.zxing_reference / "video_records" / f"{index:02d}.json.gz"
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        previous = json.load(handle)
    assert previous["video"] == video
    replay = {
        p["print_order"]: {f["frame"]: f["methods"]["zxing"] for f in p["frames"]}
        for p in previous["passages"]
    }
    adjusted = []
    for original in references:
        prior = replay[original[3]]
        hits = [frame for frame, value in prior.items() if value[0]]
        ref = list(original)
        ref[10], ref[11], ref[13] = len(hits), sum(r[1] for r in prior.values()), min(hits) if hits else None
        adjusted.append(tuple(ref))
    print_orders = iter(ref[3] for ref in adjusted)
    frame_index = -1

    def frame_context(image, regions):
        nonlocal frame_index
        frame_index += 1
        if not regions:
            return frame_index, False, (0, 0)
        dark, elapsed = timed(lambda: is_low_brightness(*scene_brightness(image)))
        return frame_index, dark, tuple(t / regions for t in elapsed)

    def measure_region(order, crop, half, expected, context):
        frame_index, dark, scene_time = context
        expected_hex = expected.hex()
        raw, raw_time = timed(decoder.read_zxing, crop)
        baseline = serialize(raw, half, expected_hex, raw_time)
        prior = replay[order][frame_index]
        if (baseline[:2], sorted(baseline[4])) != (prior[:2], sorted(prior[4])):
            raise ValueError(f"ZXing reference differs at {video}, print {order}, frame {frame_index}")
        alternate, tried, retry_time = [], False, (0, 0)
        if not raw:
            (alternate, tried), retry_time = timed(read_retinex_retry, decoder.read_zxing, model, crop,
                                                   scene_dark=dark)
        adaptive = serialize(raw or alternate, half, expected_hex, add_time(raw_time, scene_time, retry_time), tried)
        assert not baseline[0] or adaptive[0]
        return baseline, adaptive

    return measure_video((index, video, adjusted), dataset=args.dataset, payloads=payloads,
                         make_readers=lambda: next(print_orders), measure_frame=measure_region,
                         frame_context=frame_context)


def passage_outcome(ref, series, method):
    frames = {frame for frame, _, *scores in series if scores[method][0]}
    first = (min(frames) - ref[6]) * 1000 / FPS if frames else None
    return frames, first


def summary(passages, method):
    results = [row[method + 2] for _, series in passages for row in series]
    latency = [passed for ref, series in passages
               for _, passed in [passage_outcome(ref, series, method)] if passed is not None]
    cpu = [r[2][0] for r in results]
    wall = [r[2][1] for r in results]
    return [METHODS[method], len(passages), len(latency), len(results), sum(r[0] for r in results),
            sum(r[1] for r in results), sum(r[3] for r in results), np.median(latency) if latency else None,
            sum(cpu) / 1e9, sum(wall) / 1e9, *describe(cpu, 1e6), *describe(wall, 1e6)]


def write_results(path, passages):
    workbook = Workbook()
    totals = workbook.active
    totals.title = "Sonuçlar"
    totals.append(["Işık", "Yöntem", "Geçiş", "Doğru geçiş", "ROI", "Doğru kare", "Yanlış içerikli kare",
                   "Retinex tetikleme", "Medyan ilk okuma (video ms)", "Toplam CPU (sn)", "Toplam duvar (sn)",
                   *[f"{clock} {stat} (ms)" for clock in ("CPU", "Duvar") for stat in PERCENTILES]])
    movements = workbook.create_sheet("Eşleştirilmiş Farklar")
    movements.append(["Işık", "Ek doğru geçiş", "Kaybedilen geçiş", "Ek doğru kare", "Kaybedilen kare",
                      "İlk okuma öne çekilen geçiş"])
    details = workbook.create_sheet("Geçişler")
    details.append(["Video", "Işık", "QR", "Açı", "Baskı sırası", "Baskı türü", "İlk görünür kare",
                    "ZXing doğru kare", "Adaptif doğru kare", "ZXing ilk okuma (ms)", "Adaptif ilk okuma (ms)",
                    "Retinex tetikleme", "Ek okunan baskı"])
    frames = workbook.create_sheet("Kareler")
    frames.append(["Video", "Baskı sırası", "Kare", "Sahne loş", "Retinex denendi",
                   "ZXing doğru", "Adaptif doğru", "ZXing yanlış", "Adaptif yanlış", "ZXing CPU (ms)",
                   "Adaptif CPU (ms)", "ZXing duvar (ms)", "Adaptif duvar (ms)", "ZXing çıktıları (hex)",
                   "Adaptif çıktıları (hex)"])

    groups = defaultdict(list)
    for ref, series in passages:
        groups[ref[1]].append((ref, series))
        a, a_first = passage_outcome(ref, series, 0)
        b, b_first = passage_outcome(ref, series, 1)
        assert a <= b
        details.append([ref[5], ref[1], ref[0], ref[2], ref[3], ref[4], ref[6], len(a), len(b), a_first,
                        b_first, sum(row[3][3] for row in series), bool(b and not a)])
        for frame, (_, dark, _), baseline, adaptive in series:
            frames.append([ref[5], ref[3], frame, dark, adaptive[3], baseline[0], adaptive[0], baseline[1],
                           adaptive[1], baseline[2][0] / 1e6, adaptive[2][0] / 1e6, baseline[2][1] / 1e6,
                           adaptive[2][1] / 1e6, json.dumps(baseline[4]), json.dumps(adaptive[4])])
    for light in LIGHTS:
        subset = passages if light == "Tümü" else groups[light]
        for method in range(2):
            row = [light, *summary(subset, method)]
            totals.append(row)
            print(row[:12], flush=True)
        old, new = zip(*[(passage_outcome(ref, series, 0), passage_outcome(ref, series, 1)) for ref, series in subset])
        movements.append([light, sum(not a[0] and bool(b[0]) for a, b in zip(old, new)),
                          sum(bool(a[0]) and not b[0] for a, b in zip(old, new)),
                          sum(len(b[0] - a[0]) for a, b in zip(old, new)),
                          sum(len(a[0] - b[0]) for a, b in zip(old, new)),
                          sum(a[1] is not None and b[1] is not None and b[1] < a[1] for a, b in zip(old, new))])
    notes = workbook.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    for row in (
        ("Girdi", "72 video, 360 baskı geçişi, 22.801 tam görünür QR bölgesi. Eski ZXing-C++ koşusundaki tüm ROI anahtarları ve çıkan baytlar yeniden doğrulandı."),
        ("Yeniden deneme", "Özgün ROI'de ZXing-C++ hiç içerik döndürmezse ve tam kamera sahnesi ile özgün QR bölgesinin medyanı ≤80, P90 değeri ≤135 ise Retinex aydınlatması uygulanır. Kırpılmış mevcut Retinex çıktısı aynı ZXing-C++ seçenekleriyle yeniden okunur."),
        ("Bölge ve sahne", "Sahne ölçümünün uzun kenarı en fazla 160 piksel, ROI ölçümünün uzun kenarı en fazla 480 piksel. Çekim ışık etiketleri yalnız sonuç gruplamasında kullanıldı."),
        ("Ölçüm", "Aynı tek çalışanlı koşuda doğrudan ZXing-C++ ve ek aşamalar zamanlandı. Adaptif akış için ölçülen aşamalar toplandı. Sahne kontrolü aynı kamera karesindeki görünür bölgelere bölüştürüldü. Video okuma, ROI çıkarma ve model kurulum süreleri kapsam dışı."),
        ("Yazılım", f"ZXing-C++ {version('zxing-cpp')}, OpenCV {cv.__version__}, PyTorch {torch.__version__}, Python {platform.python_version()}."),
        ("Başarı", "Beklenen QR baytlarını en az bir tam görünür karede döndüren baskı geçişi başarılıdır. İlk doğru okuma süresi 30 FPS nominal video zamanından alındı."),
    ):
        notes.append(row)
    for sheet in workbook:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 44
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[get_column_letter(cell.column)].width = 21
    for sheet, col in ((totals, "B"), (frames, "A"), (details, "A")):
        sheet.column_dimensions[col].width = 44
    notes.column_dimensions["B"].width = 113
    for row in notes.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[row[0].row].height = 44
    temporary = path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    workbook.close()
    check = load_workbook(temporary, read_only=True, data_only=True)
    try:
        assert check["Geçişler"].max_row == 361 and check["Kareler"].max_row == 22802
    finally:
        check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--zxing-reference", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.workers != 1:
        parser.error("Use a new output file and --workers 1.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.skip_zxing, args.wechat_models = False, None
    decoder = DecoderComparators(args)
    model = load_model()
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    passages = []
    for i, job in enumerate(jobs, 1):
        passages.extend(measure_one_video(job, args=args, payloads=payloads, decoder=decoder, model=model))
        if i % 8 == 0:
            print(f"{i}/72", flush=True)
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    write_results(args.output, passages)


if __name__ == "__main__":
    main()
