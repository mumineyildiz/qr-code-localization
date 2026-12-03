"""Export the major-revision QR experiment from per-video replay records."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from revision_qr_replay import (
    ADAPTIVE, ARMS, BASE, CLAHE, DEFAULT, PRIMARY, PROPOSED, REFERENCE_COUNTS, SCALED, SETTINGS,
    add_time, is_dark,
)


FPS = 30
BENCHMARK = "Çözücü karşılaştırması"
HARD = "Zor ROI"
INTEGRATED = "V2 + CLAHE üzerine"
RESCALE = "Retinex ölçekleme"
RESCALE_HARD = "Retinex ölçekleme / zor ROI"
SWEEP = "Eşik duyarlılığı"
NAMES = {
    BASE: "Pyzbar V2", CLAHE: "V2 + CLAHE", ADAPTIVE: "V2 + adaptif Retinex",
    PROPOSED: "Önerilen V2 → CLAHE → loşta Retinex", SCALED: "Önerilen, ölçeklenmiş Retinex",
    "opencv": "OpenCV V2", "zxing": "ZXing-C++", "wechat": "WeChatQRCode",
    ARMS[0]: "Özgün gri → doğrudan Pyzbar", ARMS[1]: "Özgün gri → sabit geometri ve eşikleme → Pyzbar",
    ARMS[2]: "Retinex → doğrudan Pyzbar", ARMS[3]: "Retinex → sabit geometri ve eşikleme → Pyzbar",
    **{name: f"{name} ({m}, {p}, {scene}, {roi})" for name, (m, p, scene, roi) in SETTINGS.items()},
}
PASSAGE_COLUMNS = ["Video", "QR", "Işık", "Çekim açısı", "Baskı sırası", "Baskı türü", "Beklenen QR (hex)",
                   "İlk görünür kare", "Son görünür kare", "Aile", "Yöntem", "Değerlendirilen ROI",
                   "Doğru kare", "Yanlış içerikli kare", "Retinex tetikleme", "İlk doğru kare",
                   "İlk doğru okuma (video ms)", "ROI CPU toplam (ms)", "ROI duvar toplam (ms)"]
ROI_COLUMNS = ["video", "qr", "light", "angle", "print_order", "print_type", "frame", "expected_hex",
               "family", "method", "correct", "wrong_content", "retinex_triggered", "cpu_ms", "wall_ms",
               "returned_hex_method_in_roi", "reference_hard_roi", "fixed_quad_xy", "roi_height", "roi_width"]
PERCENTILES = ("Ortalama", "Medyan", "P90", "P95")
METRICS = ["Grup", "Yöntem", "Zaman kaynağı", "Geçiş", "Doğru geçiş", "ROI sayısı", "Doğru kare",
           "Yanlış içerikli kare", "Retinex tetikleme", "İlk doğru okuma medyan (video ms)",
           "İlk doğru okuma P90 (video ms)", "Kamera karesi (≥1 ROI)",
           "ROI CPU toplam (sn)", "ROI duvar toplam (sn)",
           *[f"{kind} {stat} (ms)" for kind in ("ROI CPU", "ROI duvar", "Kamera karesi CPU", "Kamera karesi duvar")
             for stat in PERCENTILES]]
PAIR_COLUMNS = ["Aile", "Işık", "Temel", "Karşılaştırma", "Ek doğru geçiş", "Kaybedilen geçiş", "Ek doğru kare",
                "Kaybedilen kare", "Ortak doğru geçiş", "Daha erken", "Aynı", "Daha geç",
                "Eşleşmiş medyan ilk okuma farkı (ms)"]


def add_observation(base, alternative, gate_time):
    trial = alternative if alternative is not None else base
    times = add_time(base[2], gate_time, alternative[2] if alternative is not None else (0, 0))
    return [trial[0], trial[1], times, trial[3], trial[4]]


def gate_cost(frame, setting):
    median, p90, scene, roi = setting
    values, scene_time = frame["scene"][str(scene)]
    roi_time = (frame["roi_metrics"][str(roi)][1] if frame["foreground_empty"]
                and is_dark(values, (median, p90)) else (0, 0))
    return add_time(scene_time, roi_time)


def variants(frame):
    known = frame["methods"]
    for name in (*PRIMARY, "opencv", "zxing", "wechat"):
        if name in known:
            yield BENCHMARK, name, known[name]
    yield RESCALE, PROPOSED, known[PROPOSED]
    yield RESCALE, SCALED, known[SCALED]
    yield INTEGRATED, CLAHE, known[CLAHE]
    yield INTEGRATED, PROPOSED, known[PROPOSED]
    base_gate = gate_cost(frame, DEFAULT)
    if frame["hard"]:
        assert set(frame["arms"]) == set(ARMS) and frame["retinex"] is not None
        yield HARD, PROPOSED, frame["retinex"]
        yield RESCALE_HARD, PROPOSED, frame["retinex"]
        # The clipped and rescaled alternatives share the same V2, CLAHE and gate cost.
        scaled = known[SCALED]
        scaled_cost = [a - b - c for a, b, c in zip(scaled[2], known[CLAHE][2], base_gate)]
        yield RESCALE_HARD, SCALED, [scaled[0], scaled[1], scaled_cost, scaled[3], scaled[4]]
        for name, arm in frame["arms"].items():
            yield HARD, name, arm
    for name in ARMS:
        yield INTEGRATED, name, add_observation(known[CLAHE], frame["arms"].get(name), base_gate)
    yield SWEEP, CLAHE, known[CLAHE]
    for name, setting in SETTINGS.items():
        eligible = frame["gates"][name]
        assert not eligible or frame["retinex"] is not None
        estimate = add_observation(known[CLAHE], frame["retinex"] if eligible else None, gate_cost(frame, setting))
        if name == "reference":
            original = known[PROPOSED]
            assert estimate[:2] == original[:2] and estimate[3:] == original[3:]
            assert np.allclose(estimate[2], original[2], rtol=0, atol=1e-5)
            estimate = original
        yield SWEEP, name, estimate


def describe(values, scale=1.0):
    if not values:
        return [None, None, None, None]
    a = np.asarray(values, dtype=np.float64) / scale
    return [float(a.mean()), *[float(x) for x in np.percentile(a, (50, 90, 95))]]


def timing_source(family, method):
    if family == SWEEP and method not in (CLAHE, "reference"):
        return "Önbellekten koşullu maliyet tahmini"
    if method in ("opencv", "zxing", "wechat", BASE):
        return "Tek çağrıda doğrudan ölçüm"
    return "Ölçülen aşamaların toplamı"


class Group:
    def __init__(self):
        self.roi = [[], []]
        self.camera = defaultdict(lambda: [0, 0])
        self.passage = {}
        self.correct = 0
        self.wrong = 0
        self.triggered = 0

    def register(self, video, frame, result):
        hit, wrong, times, used, _ = result
        self.correct += hit
        self.wrong += wrong
        self.triggered += used
        all_rois = self.camera[video, frame]
        for i in range(2):
            self.roi[i].append(times[i])
            all_rois[i] += times[i]

    def summary(self, light, family, method):
        latency = [p["latency"] for p in self.passage.values() if p["latency"] is not None]
        times = [list(t) for t in zip(*self.camera.values())] if self.camera else [[], []]
        return [light, NAMES[method], timing_source(family, method), len(self.passage), len(latency),
                len(self.roi[0]), self.correct, self.wrong, self.triggered,
                float(np.median(latency)) if latency else None,
                float(np.percentile(latency, 90)) if latency else None, len(self.camera),
                sum(self.roi[0]) / 1e9, sum(self.roi[1]) / 1e9,
                *[x for series in (*self.roi, *times) for x in describe(series, 1e6)]]


def collect(dataset, workbook, path):
    groups = defaultdict(Group)
    details = workbook.create_sheet("Baskı geçişleri")
    details.append(PASSAGE_COLUMNS)
    rescues = workbook.create_sheet("Zor ROI doğru okumaları")
    rescues.append(["Video", "Işık", "Baskı sırası", "Baskı türü", "Kare", "Yöntem", "Beklenen QR (hex)"])
    audit = workbook.create_sheet("Kaynak doğrulama")
    audit.append(["Video", "Çevrilen video karesi", "Baskı", "Tam görünür ROI", *PRIMARY])
    signatures = set()
    discrepancies = {m: {"count": 0, "first": None} for m in PRIMARY}
    scopes = ("Tümü", "Loş")
    with gzip.open(path, "wt", compresslevel=3, encoding="utf-8-sig", newline="") as handle:
        trace = csv.writer(handle)
        trace.writerow(ROI_COLUMNS)
        for video in dataset:
            name = video["video"]
            audit.append([name, video["video_frames"], len(video["passages"]),
                          sum(len(p["frames"]) for p in video["passages"]),
                          *[video["mismatches"][m]["count"] for m in PRIMARY]])
            for method in PRIMARY:
                check = video["mismatches"][method]
                discrepancy = discrepancies[method]
                discrepancy["count"] += check["count"]
                if discrepancy["first"] is None:
                    discrepancy["first"] = check["first"]
            for p in video["passages"]:
                info = [name, p["qr"], p["light"], p["angle"], p["print_order"], p["print_type"], p["expected_hex"]]
                key = name, p["print_order"]
                relevant = [scope for scope in scopes if scope == "Tümü" or p["light"] == scope]
                results = defaultdict(list)
                for frame in p["frames"]:
                    f = frame["frame"]
                    signature = (*key, f)
                    assert signature not in signatures, signature
                    signatures.add(signature)
                    for family, method, record in variants(frame):
                        results[family, method].append((f, record))
                        if family == HARD and record[0]:
                            rescues.append([name, p["light"], p["print_order"], p["print_type"], f,
                                            NAMES[method], p["expected_hex"]])
                        for scope in relevant:
                            groups[family, scope, method].register(name, f, record)
                        trace.writerow([*info[:6], f, info[6], family, method, int(record[0]), int(record[1]),
                                        int(record[3]), record[2][0] / 1e6, record[2][1] / 1e6,
                                        json.dumps(record[4], ensure_ascii=False, separators=(",", ":")),
                                        int(frame["hard"]), json.dumps(frame["fixed_quad"]), *frame["shape"]])
                for (family, method), records in results.items():
                    hits = {f for f, r in records if r[0]}
                    first = min(hits) if hits else None
                    latency = None if first is None else (first - p["first_visible"]) * 1000 / FPS
                    result = {"hits": hits, "first": first, "latency": latency}
                    for scope in relevant:
                        groups[family, scope, method].passage[key] = result
                    details.append([*info, p["first_visible"], p["last_visible"], family, NAMES[method], len(records),
                                    len(hits), sum(r[1] for _, r in records), sum(r[3] for _, r in records),
                                    first, latency, *[sum(r[2][i] for _, r in records) / 1e6 for i in range(2)]])
    checks = {"videos": len(dataset), "passages": sum(len(d["passages"]) for d in dataset),
              "roi_pairs": len(signatures), "camera_frames": sum(d["video_frames"] for d in dataset),
              "original_differences": discrepancies}
    return groups, checks


def compare(before, after):
    assert before.passage.keys() == after.passage.keys()
    gained, lost = [], []
    frame_gain = frame_loss = 0
    deltas = []
    for key, entry in before.passage.items():
        other = after.passage[key]
        a, b = entry["hits"], other["hits"]
        if b and not a:
            gained.append(key)
        if a and not b:
            lost.append(key)
        frame_gain += len(b - a)
        frame_loss += len(a - b)
        if a and b:
            deltas.append(other["latency"] - entry["latency"])
    stats = [len(gained), len(lost), frame_gain, frame_loss, len(deltas), sum(d < 0 for d in deltas),
             sum(d == 0 for d in deltas), sum(d > 0 for d in deltas),
             float(np.median(deltas)) if deltas else None]
    assert len(gained) - len(lost) == (sum(bool(r["hits"]) for r in after.passage.values())
                                      - sum(bool(r["hits"]) for r in before.passage.values()))
    assert frame_gain - frame_loss == after.correct - before.correct
    return stats, gained, lost


def define_pairs():
    return {
        BENCHMARK: [(BASE, PROPOSED), (CLAHE, PROPOSED), (ADAPTIVE, PROPOSED), ("opencv", PROPOSED),
                    (PROPOSED, "zxing"), (BASE, "zxing"), (PROPOSED, "wechat"), (BASE, "wechat"),
                    ("zxing", "wechat")],
        HARD: [(ARMS[0], ARMS[2]), (ARMS[1], ARMS[3]), (ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]),
               (ARMS[3], PROPOSED)],
        INTEGRATED: [(CLAHE, arm) for arm in (*ARMS, PROPOSED)] + [(ARMS[0], ARMS[2]), (ARMS[1], ARMS[3])],
        RESCALE: [(PROPOSED, SCALED)],
        RESCALE_HARD: [(PROPOSED, SCALED)],
        SWEEP: [(CLAHE, method) for method in SETTINGS] + [("reference", method) for method in SETTINGS if method != "reference"],
    }


def style_workbook(book):
    fills = PatternFill("solid", fgColor="173C54")
    for sheet in book:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.row_dimensions[1].height = 43
        for column in sheet[1]:
            column.fill = fills
            column.font = Font(bold=True, color="FFFFFF")
            column.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[get_column_letter(column.column)].width = 22 if sheet.title != "Yöntem" else 45
        if sheet.title in ("Çözücüler", "Ayrıştırma", "Ölçekleme", "Eşik taraması"):
            sheet.column_dimensions["B"].width = 49
            sheet.column_dimensions["C"].width = 34
        elif sheet.title == "Yöntem":
            sheet.column_dimensions["B"].width = 122
            for row in sheet.iter_rows(min_row=2):
                row[1].alignment = Alignment(wrap_text=True, vertical="center")
                sheet.row_dimensions[row[0].row].height = 36
        elif sheet.title == "Eşleşmiş sonuç":
            sheet.column_dimensions["C"].width = 42
            sheet.column_dimensions["D"].width = 42
        elif sheet.title == "Baskı geçişleri":
            sheet.column_dimensions["A"].width = 43
            sheet.column_dimensions["K"].width = 43
        elif sheet.title == "Zor ROI doğru okumaları":
            sheet.column_dimensions["A"].width = 43
            sheet.column_dimensions["F"].width = 50
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000"


def read_records(folder):
    files = sorted((folder / "video_records").glob("*.json.gz"))
    records = []
    for file in files:
        with gzip.open(file, "rt", encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records


def compare_opencv_archive(records, path):
    archive = {}
    for ref, frames in json.loads(path.read_text()):
        for frame in frames:
            archive[ref[5], ref[3], frame[0]] = frame[2][:2]
    checked = 0
    differences = []
    counts = defaultdict(int)
    old_hits = new_hits = 0
    for video in records:
        for passage in video["passages"]:
            for frame in passage["frames"]:
                key = video["video"], passage["print_order"], frame["frame"]
                old = archive[key]
                current = frame["methods"]["opencv"]
                checked += 1
                old_hits += old[0]
                new_hits += current[0]
                if old != current[:2]:
                    differences.append([*key, old, current[:2], current[4]])
                    counts[video["video"]] += 1
    return {"source": str(path), "checked": checked, "previous_correct_frames": old_hits,
            "current_correct_frames": new_hits, "count": len(differences), "first": differences[0] if differences else None,
            "counts_by_video": dict(counts)}


def number(value, places=1):
    return f"{value:,.{places}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def report_text(folder, metadata, checks, groups, paired_rows, commands):
    def result(family, scope, method):
        value = groups[family, scope, method]
        return dict(zip(METRICS, value.summary(scope, family, method)))

    def paired(family, scope, baseline, candidate):
        return next(p["metrics"] for p in paired_rows if
                    (p["family"], p["light"], p["baseline"], p["candidate"]) == (family, scope, baseline, candidate))

    def passage(row):
        return f'{row["Doğru geçiş"]}/{row["Geçiş"]}'

    def correct_roi(row):
        return f'{number(row["Doğru kare"], 0)}/{number(row["ROI sayısı"], 0)}'

    def change(row):
        return (f'{row["Ek doğru geçiş"]} ek geçiş, {row["Kaybedilen geçiş"]} kayıp geçiş, '
                f'{row["Ek doğru kare"]} ek kare, {row["Kaybedilen kare"]} kayıp kare')

    original = result(BENCHMARK, "Tümü", PROPOSED)
    outputs = [
        "QR kod okuma makalesinin major revizyon deneyleri",
        "",
        "Veri ve yeniden üretim",
        f'{checks["videos"]} video, {checks["camera_frames"]} kaynak kare, {checks["passages"]} baskı geçişi ve '
        f'{checks["roi_pairs"]} benzersiz tam görünür video–baskı–kare kaydı işlendi.',
        f'Video manifesti {metadata["git_manifest"]}. Boyut ve Git blob SHA-1 ile doğrulanan video sayısı '
        f'{sum(f["reference_hash_matched"] for f in metadata["files"].values())}.',
        f'Video dosyaları {metadata["dataset"]}/videos/00.mp4–71.mp4.',
        f'Referans köşeler {metadata["dataset"]}/identified/00.json–71.json.',
        f'Kare dönüşümleri {metadata["dataset"]}/prepared/00.npz–71.npz.',
        f'Beklenen QR içerikleri {metadata["payloads"]}. Karşılaştırma kayıtlı hex içeriğin baytlarıyla yapıldı.',
        "Özgün deneyin yöntem sayfası, bu baytların QR_video_cekim_kayit_tablosu.csv dosyasından geldiğini kaydeder. "
        "Bu koşuda önceki deneyle aynı yerel JSON kullanıldı.",
        f'ROI ve görünürlük referansı {metadata["reference"]}. Özgün deney {metadata["historical"]}.',
        "Orijinal ROI çıkarımı için compare_chen_low_light.measure_video çalıştırıldı. Ana çalışma kitabındaki her "
        "video, baskı sırası ve kare anahtarı ayrı doğrulandı.",
        "",
        "Özgün deneyle karşılaştırma",
    ]
    for method in PRIMARY:
        diff = checks["original_differences"][method]
        outputs.append(f'{NAMES[method]} — özgün {REFERENCE_COUNTS[method]}/360, '
                       f'yeni {passage(result(BENCHMARK, "Tümü", method))}, ayrışan ROI {diff["count"]}.')
        if diff["first"]:
            outputs.append(f'İlk ayrışma [video, baskı, kare, eski durum, yeni durum, beklenen hex, çıktı] {diff["first"]!r}')
    if "opencv_archive" in checks:
        audit = checks["opencv_archive"]
        outputs.append(f'OpenCV V2’nin ayrı arşivindeki {audit["checked"]} ROI ile karşılaştırmada '
                       f'{audit["previous_correct_frames"]} → {audit["current_correct_frames"]} doğru kare, '
                       f'{audit["count"]} ayrışan ROI. Arşiv {audit["source"]}.')
        if audit["first"]:
            outputs.append(f'İlk OpenCV ayrışması [video, baskı, kare, eski doğru/yanlış, yeni doğru/yanlış, çıktı] '
                           f'{audit["first"]!r}.')
            if (folder / "opencv_ayrisma_kontrolu.log").is_file():
                outputs.append("Ayrı tanı çalıştırmasında aynı ROI pikselleri kullanıldı. Farklı OpenCV rassal durum "
                               "tohumlarıyla hem doğru sonuç hem boş sonuç gözlendi. Ayrıntılar opencv_ayrisma_kontrolu.log dosyasındadır.")
    for problem in checks["input_exceptions"]:
        outputs.append(f'{problem["video"]} için eksik girdi dosyaları {", ".join(problem["missing"])}.')
    if not checks["complete"]:
        outputs.append("Bu rapor tamamlanan videolardan oluşturulmuş ara sonuçtur.")

    outputs.extend(["", "Makalede kullanılabilecek bulgular"])
    v2 = result(BENCHMARK, "Tümü", BASE)
    clahe = result(BENCHMARK, "Tümü", CLAHE)
    outputs.append(f'1. Ana akış {passage(original)} geçiş ve {correct_roi(original)} doğru ROI ile sonuçlandı. '
                   f'CLAHE’ye karşı eşleştirilmiş fark {change(paired(BENCHMARK, "Tümü", CLAHE, PROPOSED))}. '
                   f'Toplam ROI CPU {number(clahe["ROI CPU toplam (sn)"])} sn’den '
                   f'{number(original["ROI CPU toplam (sn)"])} sn’ye çıktı. Pyzbar V2 {passage(v2)} geçiş okudu.')
    hard_key = HARD, "Tümü", ARMS[0]
    if hard_key in groups:
        hard_rows = [result(HARD, "Tümü", arm) for arm in ARMS]
        outputs.append(f'2. Aynı {hard_rows[0]["ROI sayısı"]} zor ROI’de doğrudan çözme için özgün gri ve '
                       f'Retinex kolları {hard_rows[0]["Doğru kare"]} ve {hard_rows[2]["Doğru kare"]} kare okudu. '
                       f'Sabit geometri ve eşikleme altında değerler {hard_rows[1]["Doğru kare"]} ve '
                       f'{hard_rows[3]["Doğru kare"]}. İkinci çiftte köşeler, 256×256 çıktı, 42 px kenar ve '
                       "31/5 eşik ayarları ortaktı.")
        added = [result(INTEGRATED, "Tümü", arm) for arm in ARMS]
        outputs.append('3. Dört kol V2 + CLAHE’ye ayrı ayrı eklendiğinde, sırayla ' +
                       ", ".join(f'{passage(r)} geçiş ve {number(r["Doğru kare"], 0)} kare' for r in added) +
                       f' okundu. Dinamik dörtgenleriyle mevcut üretim akışı {passage(original)} geçişte başarılı oldu. '
                       'Sabit geometri kolları çevrimdışı referans dörtgenlerinden yararlanır.')
    for method, index in (("zxing", 4), ("wechat", 5)):
        if (BENCHMARK, "Tümü", method) not in groups:
            outputs.append(f'{index}. {NAMES[method]} bu çalıştırmada etkin değildi.')
            continue
        row = result(BENCHMARK, "Tümü", method)
        dim = result(BENCHMARK, "Loş", method) if (BENCHMARK, "Loş", method) in groups else None
        dim_text = f' Loşta {passage(dim)} geçiş.' if dim else ''
        outputs.append(f'{index}. {NAMES[method]} {passage(row)} geçiş ve {correct_roi(row)} ROI okudu. '
                       f'Yanlış içerikli kare {row["Yanlış içerikli kare"]}. Önerilen akıştan bu çözücüye '
                       f'geçildiğinde {change(paired(BENCHMARK, "Tümü", PROPOSED, method))}. '
                       f'Medyan ROI CPU {number(row["ROI CPU Medyan (ms)"], 3)} ms.{dim_text}')
    scaled = result(RESCALE, "Tümü", SCALED)
    outputs.append(f'6. Aynı {scaled["Retinex tetikleme"]} tetiklemede ölçeklenmiş üretim akışı '
                   f'{passage(scaled)} geçiş ve {correct_roi(scaled)} kare okudu. Kırpılmış üretim akışına '
                   f'göre {change(paired(RESCALE, "Tümü", PROPOSED, SCALED))}.')
    for scope in ("Tümü", "Loş"):
        if (SWEEP, scope, "reference") not in groups:
            continue
        sweep = [result(SWEEP, scope, name) for name in SETTINGS]
        ranges = [(min(r[k] for r in sweep), max(r[k] for r in sweep)) for k in
                  ("Retinex tetikleme", "Doğru geçiş", "Doğru kare")]
        prefix = "7. " if scope == "Tümü" else "   "
        outputs.append(f'{prefix}{scope} eşik duyarlılığı, tetikleme {ranges[0][0]}–{ranges[0][1]}, '
                       f'doğru geçiş {ranges[1][0]}–{ranges[1][1]}, doğru kare {ranges[2][0]}–{ranges[2][1]}. '
                       "Eşik seçenekleri aynı veri üzerinde tarandı ve ayrı bağımsız doğrulama yapılmadı.")
    outputs.append(f'8. Önerilen akışın ortalama/medyan/P90/P95 ROI CPU süreleri ' +
                   "/".join(number(original[f"ROI CPU {stat} (ms)"], 2) for stat in PERCENTILES) +
                   " ms. Aynı kamera karesindeki ROI süreleri toplandığında değerler " +
                   "/".join(number(original[f"Kamera karesi CPU {stat} (ms)"], 2) for stat in PERCENTILES) +
                   " ms. Bu ölçüm QR bölgelerinin işlem bütçesini gösterir.")
    outputs.extend(["", "Ölçüm ve yeniden çalıştırma bilgileri"])
    outputs.extend(f"{field} — {text}" for field, text in NOTES)
    outputs.extend(["", "Donanım ve bağımlılıklar",
                    *[line.strip() for line in metadata["cpu"].splitlines() if line.startswith(
                        ("Architecture:", "CPU(s):", "Core(s) per socket:", "Thread(s) per core:", "Model name:"))],
                    metadata["memory"], metadata["platform"], metadata["affinity"],
                    f'{metadata["workers"]} çalışan, OpenCV {metadata["opencv_threads"]} iş parçacığı, '
                    f'PyTorch {metadata["pytorch_threads"]} işlem/ {metadata["pytorch_interop_threads"]} işlemler arası iş parçacığı.',
                    *[f"{package} {value}" for package, value in metadata["software"].items()],
                    f'Retinex ağırlıkları {metadata["weights"]} SHA-256 {metadata["weights_sha256"]}.',
                    f'WeChat yapılandırması {metadata["wechat"]!r}.',
                    *[f'{file} SHA-256 {sha}' for file, sha in metadata["wechat_files_sha256"].items()],
                    "OpenCV contrib paketi bu koşuda NumPy 1.24.4 sabit tutularak kuruldu. "
                    "Arayüzlerin çalışması ve özgün deneyle uyum kare bazında sınandı.",
                    "", "Çalıştırılan komutlar",
                    "export PYTHONDONTWRITEBYTECODE=1",
                    "export " + " ".join(f"{name}={shlex.quote(value)}" for name, value in
                                         metadata.get("thread_environment", {}).items() if value),
                    f'taskset -c {metadata["affinity"].rsplit(":", 1)[-1].strip()} {commands["replay"]}',
                    commands["export"], commands["verify"], "", "Yerel çıktılar",
                    *[str((folder / name).resolve()) for name in (
                        "QR_major_revizyon_sonuclari.xlsx", "roi_iz.csv.gz", "ozet_ve_dogrulama.json",
                        "environment.json", "calistirma.log", "dogrulama.log", "video_records/")]])
    (folder / "QR_major_revizyon_raporu.txt").write_text("\n".join(outputs) + "\n", encoding="utf-8")


NOTES = [
    ("Geçiş", "En az bir tam görünür karede beklenen ham QR baytlarının eşleşmesi. Yanlış içerik, aynı ROI kabul ölçütünü sağlayan ve beklenen baytlardan farklı en az bir içerik bulunan kare sayısıdır."),
    ("Çözücü girişi", "Tüm çözücüler, özgün çözünürlükte aynı BGR ROI piksellerini aldı. Köşe merkezi ROI merkezinden 0,60 yarı kenar uzaklığında kabul edildi. Köşe veremeyen çözücü çıktıları ana deney kuralına göre değerlendirildi."),
    ("ZXing-C++", "QRCode formatı. Döndürme, küçültme ve ters çevirme açık. LocalAverage eşikleme, HRI metin modu, is_pure=False, ean_add_on_symbol=Ignore, return_errors=False, try_denoise=False. Karşılaştırma metin yerine Barcode.bytes üzerinden."),
    ("OpenCV / WeChat", "QRCodeDetector ve WeChatQRCode model çıktıları Python str olarak alındı. UTF-8 ile bayta çevrildi, metin normalizasyonu yok. Özgün OpenCV okuyucusu UnicodeDecodeError ile dönen çözümü atlar. WeChat için ONNX algılama ve süper çözünürlük açık."),
    ("Zor ROI seçimi", "V2 ve CLAHE herhangi bir içerik döndürmedi ve aynı sahne ile QR bölgesi loşluk koşulu sağlandı. Dört kol aynı seçilmiş ROI’lerin tamamında çalıştı."),
    ("Ortak dörtgen", "identified/XX.json içindeki bağımsız referans köşeleri prepared/XX.npz içindeki ters kare dönüşümü ile kareye taşınıp ROI koordinatına çevrildi. Her iki kolda aynı matris, 256×256 çıktı ve 42 piksel beyaz kenar. Gaussian adaptif eşik blockSize 31 ve C 5."),
    ("Özgün Retinex çıktısı", "BGR → RGB → 0–1 → modelin aydınlatma katmanı → 0–1 kırpma → 255 ile çarpma → yuvarlama → uint8 → gri. Üretim kolu Retinex sonrası doğrudan okur ve gerekirse kendi dörtgen tespitiyle yeniden dener."),
    ("Ölçeklenmiş Retinex çıktısı", "Tanı betiği /tmp/qr72/diagnose_retinex_saturation.py ile aynı. Aydınlatılan tüm RGB kanalları 8 bit dönüşümünden önce ortak max(1, maxRGB) değerine bölündü. Ardından 0–1, 255, yuvarlama, uint8 ve gri. Aynı çözücü akışı."),
    ("Eşik sırası", "Yöntem adındaki değerler sırasıyla medyan, P90, sahne uzun kenarı ve ROI uzun kenarıdır. Referans (80, 135, 160, 480). Her ayarda tek bir değer değiştirildi ve seçenekler bu 72 video üzerinde tarandı."),
    ("Ölçülen zaman", "Tek çalışan. Aynı karede doğrudan ölçülen thread CPU ve monoton duvar saati süreleri. Birden çok adım içeren yöntemde ilgili aşamaların süreleri toplandı. Video açma/okuma, ROI kırpma, model yükleme ve sonuç kaydı hariç."),
    ("Tahmin edilen zaman", "Referans dışındaki eşik ayarlarında, gerçekten ölçülmüş parlaklık ve çözme aşamaları kayıttan koşullara göre toplandı. Bu ayarlar ayrı tam akış zamanlaması olarak sunulmaz."),
    ("Kamera karesi toplamı", "Aynı video ve kaynak karedeki değerlendirilen tüm ROI sürelerinin toplamı. Ölçülen tam karelik uçtan uca kamera gecikmesi değildir. Parlaklık sahne süresi tam görünür ROI sayısıyla paylaştırılır."),
    ("İlk doğru okuma", "İlk doğru kare − ilk tam görünür kare, 30 FPS nominal hızla ms’ye dönüştürüldü. Medyan ve P90 yalnızca mutlak doğru okuma bulunan geçişler üzerinden."),
    ("İzlenebilirlik", "roi_iz.csv.gz ve video_records/XX.json.gz kare düzeyinde veri içerir. Özgün dörtgen, durum, olası konum filtresi, dönen baytlar, eşik ve süre bilgisi saklandı."),
]


def export(folder, allow_partial, opencv_reference=None):
    metadata = json.loads((folder / "environment.json").read_text())
    records = read_records(folder)
    if not records:
        raise SystemExit("No completed video records")
    complete = len(records) == 72
    if not complete and not allow_partial:
        raise SystemExit(f"Only {len(records)} completed videos. Use --allow-partial for a labelled interim export.")
    workbook = Workbook()
    workbook.remove(workbook.active)
    destination_sheets = {
        "Çözücüler": (BENCHMARK,), "Ayrıştırma": (HARD, INTEGRATED),
        "Ölçekleme": (RESCALE, RESCALE_HARD), "Eşik taraması": (SWEEP,),
    }
    for name, scope in destination_sheets.items():
        workbook.create_sheet(name).append(["Aile", *METRICS])
    pair_sheet = workbook.create_sheet("Eşleşmiş sonuç")
    pair_sheet.append(PAIR_COLUMNS)
    moved = workbook.create_sheet("Kazanılan kaybedilen geçiş")
    moved.append(["Aile", "Işık", "Temel", "Karşılaştırma", "Durum", "Video", "Baskı sırası"])
    trace_path = folder / "roi_iz.csv.gz"
    groups, checks = collect(records, workbook, trace_path)
    if opencv_reference:
        comparison = compare_opencv_archive(records, opencv_reference)
        checks["opencv_archive"] = comparison
        source_audit = workbook["Kaynak doğrulama"]
        column = source_audit.max_column + 1
        source_audit.cell(1, column, "Ayrı OpenCV arşivi farkı")
        for row in range(2, source_audit.max_row + 1):
            source_audit.cell(row, column, comparison["counts_by_video"].get(source_audit.cell(row, 1).value, 0))
    checks["complete"] = complete
    checks["input_exceptions"] = metadata["missing"]
    if complete:
        assert (checks["passages"], checks["roi_pairs"], checks["camera_frames"]) == (360, 22801, 17752)
    checks["new_reference_counts"] = {m: groups[BENCHMARK, "Tümü", m].summary("Tümü", BENCHMARK, m)[4] for m in PRIMARY}
    checks["old_reference_counts"] = REFERENCE_COUNTS
    if complete and all(not d["count"] for d in checks["original_differences"].values()):
        assert checks["new_reference_counts"] == REFERENCE_COUNTS
    summaries, pairs = [], []
    for sheet, families in destination_sheets.items():
        ws = workbook[sheet]
        for family in families:
            for (fam, scope, method), value in groups.items():
                if fam == family:
                    row = [family, *value.summary(scope, family, method)]
                    summaries.append(dict(zip(("Aile", *METRICS), row)))
                    ws.append(row)
    for family, comparisons in define_pairs().items():
        for scope in ("Tümü", "Loş"):
            for baseline, candidate in comparisons:
                before, after = groups.get((family, scope, baseline)), groups.get((family, scope, candidate))
                if before is None or after is None:
                    continue
                delta, gained, lost = compare(before, after)
                row = [family, scope, NAMES[baseline], NAMES[candidate], *delta]
                pair_sheet.append(row)
                pairs.append({"family": family, "light": scope, "baseline": baseline, "candidate": candidate,
                              "metrics": dict(zip(PAIR_COLUMNS[4:], delta)), "gained": gained, "lost": lost})
                for status, changes in (("Kazanıldı", gained), ("Kaybedildi", lost)):
                    for name, order in changes:
                        moved.append([*row[:4], status, name, order])
    notes = workbook.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    for row in NOTES:
        notes.append(row)
    notes.append(("Tamlık", f"{checks['videos']} video, {checks['passages']} baskı, {checks['roi_pairs']} ROI."))
    notes.append(("Sürüm", json.dumps(metadata["software"], ensure_ascii=False)))
    notes.append(("Giriş dosyaları", json.dumps({k: metadata[k] for k in ("dataset", "payloads", "reference", "historical")},
                                               ensure_ascii=False)))
    style_workbook(workbook)
    final_xlsx = folder / "QR_major_revizyon_sonuclari.xlsx"
    temp = final_xlsx.with_suffix(".tmp.xlsx")
    workbook.save(temp)
    workbook.close()
    check = load_workbook(temp, read_only=True)
    try:
        assert check["Baskı geçişleri"].max_row > checks["passages"]
        assert check["Eşleşmiş sonuç"].max_row == len(pairs) + 1
        assert check["Kaynak doğrulama"].max_row == len(records) + 1
    finally:
        check.close()
    temp.replace(final_xlsx)
    replay = list(metadata["command"])
    replay.insert(1, "-u")
    verify_command = [sys.executable, str(Path(__file__).with_name("revision_qr_verify.py")), str(folder)]
    if opencv_reference:
        verify_command.extend(("--opencv-reference", str(opencv_reference)))
    commands = {"replay": shlex.join(replay), "export": shlex.join([sys.executable, *sys.argv]),
                "verify": shlex.join(verify_command)}
    details = {"validation": checks, "summary": summaries, "pairs": pairs, "commands": commands}
    (folder / "ozet_ve_dogrulama.json").write_text(json.dumps(details, indent=2, ensure_ascii=False))
    report_text(folder, metadata, checks, groups, pairs, commands)
    print(f"{len(records)} videos, {checks['passages']} passages, {checks['roi_pairs']} ROIs; {final_xlsx}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_folder", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--opencv-reference", type=Path, help="Compare with an existing per-frame OpenCV JSON archive")
    args = parser.parse_args()
    export(args.result_folder, args.allow_partial, args.opencv_reference)


if __name__ == "__main__":
    main()
