"""Export the six-pipeline ZXing benchmark, with source ROI and passage results."""

import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_rotation import paired
from compare_zxing_extra_low_light import SUMMARY, group_metrics
from compare_zxing_retinex import LIGHTS, passage_outcome
from compare_zxing_single_run import METHODS


def make_sheet(book, name, header, widths):
    sheet = book.create_sheet(name)
    sheet.freeze_panes = "B2"
    sheet.row_dimensions[1].height = 39
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    cells = []
    for label in header:
        cell = WriteOnlyCell(sheet, value=label)
        cell.fill = PatternFill("solid", fgColor="183A50")
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cells.append(cell)
    sheet.append(cells)
    return sheet


def append_summary(sheet, values, formats, highlight):
    cells = []
    for index, value in enumerate(values):
        cell = WriteOnlyCell(sheet, value=value)
        if index in formats:
            cell.number_format = formats[index]
        if highlight:
            cell.fill = PatternFill("solid", fgColor="D5EEE9")
            cell.font = Font(bold=True, color="174C49")
        cells.append(cell)
    sheet.append(cells)


def filter_sheet(sheet, columns, rows):
    sheet.auto_filter.ref = f"A1:{get_column_letter(columns)}{rows+1}"


def load_records(directory):
    meta = json.loads((directory / "environment.json").read_text())
    if tuple(meta["methods"]) != METHODS or meta["affinity"] != [meta["cpu"]] or len(meta["videos"]) != 72:
        raise ValueError("Wrong configuration or affinity for the single-run workbook.")
    expected = json.loads(Path(meta["inputs"]["payloads"]).read_text())
    passages, keys, pass_keys = [], set(), set()
    scene_counts = [0] * len(METHODS)
    for i, video in enumerate(meta["videos"]):
        with gzip.open(directory / f"{i:02}.json.gz", "rt", encoding="utf-8") as stream:
            record = json.load(stream)
        if (record["index"], record["video"], record["cpu"], len(record["passages"])) != (i, video, meta["cpu"], 5):
            raise ValueError(f"Malformed video record for {video}")
        scene_counts = [a + b for a, b in zip(scene_counts, record["scene_checks"], strict=True)]
        for ref, series in record["passages"]:
            key = video, ref[3]
            if key in pass_keys or ref[5] != video or (series[0][0], series[-1][0], len(series)) != tuple(ref[6:9]):
                raise ValueError(f"Unexpected ground truth or ROI count at {key}")
            pass_keys.add(key)
            wanted = expected[video.split("_")[2]]
            for frame, _, *scores, stages in series:
                roi = *key, frame
                if roi in keys or len(scores) != len(METHODS):
                    raise ValueError(f"Duplicate or incomplete ROI at {roi}")
                keys.add(roi)
                for stage, (correct, wrong, duration, enhanced, readings) in zip(stages, scores, strict=True):
                    accepted = [payload for payload, _, valid in readings if valid]
                    if (correct, wrong, enhanced) != (wanted in accepted, any(x != wanted for x in accepted),
                                                       stage in ("LIME", "Retinex")) or min(duration) <= 0:
                        raise ValueError(f"Wrong byte classification, stage or timing at {roi}")
            passages.append((ref, series))
    dim = [p for p in passages if p[0][1] == "Loş"]
    if (len(pass_keys), len(keys), len(dim), sum(len(s) for _, s in dim)) != (360, 22801, 120, 6531):
        raise ValueError("Unexpected dataset or dim-subset coverage.")
    return meta, passages, expected, scene_counts


def summaries(book, passages):
    light_header = ["Işık", "Yöntem", *SUMMARY]
    lights = make_sheet(book, "Işık Koşuluna Göre", light_header, [17, 42] + [21] * len(SUMMARY))
    pair_header = ["Işık", "Referans", "Karşılaştırma", "Ek geçiş", "Kayıp geçiş", "Ek ROI", "Kayıp ROI",
                   "Ortak geçiş", "Daha erken", "Aynı", "Daha geç", "Medyan ilk okuma farkı (video ms)", "CPU farkı (s)"]
    pairs = make_sheet(book, "Eşleştirilmiş Farklar", pair_header, [17, 42, 42] + [21] * (len(pair_header)-3))
    groups = {light: passages if light == "Tümü" else [p for p in passages if p[0][1] == light] for light in LIGHTS}
    stats = {}
    for light, subset in groups.items():
        d = [group_metrics(subset, i) for i in range(len(METHODS))]
        stats[light] = d
        for i, method in enumerate(METHODS):
            append_summary(lights, [light, method, *d[i]], {j: "0.00" for j in range(8, len(light_header))},
                           i == len(METHODS)-1)
        for a, b in combinations(range(len(METHODS)), 2):
            append_summary(pairs, [light, METHODS[a], METHODS[b], *paired(subset,a,b), d[b][8]-d[a][8]],
                           {11: "0.00", 12: "0.00"}, b == len(METHODS)-1)
    filter_sheet(lights, len(light_header), len(groups)*len(METHODS))
    filter_sheet(pairs, len(pair_header), len(groups)*len(tuple(combinations(METHODS,2))))
    return stats


MAIN_HEADER = ["Yöntem", "Doğru geçiş (/360)", "Loşta doğru geçiş (/120)", "Doğru ROI (/22.801)",
               "Loşta doğru ROI (/6.531)", "Toplam CPU (s)", "Loşta CPU (s)", "Toplam duvar (s)",
               "ROI CPU P90 (ms)", "Loşta ROI CPU P90 (ms)", "İlk okuma medyanı (video ms)",
               "İlk okuma P90 (video ms)", "Loşta ilk okuma P90 (video ms)", "İyileştirme çağrısı",
               "Sahne kontrolü yapılan kare", "Yanlış içerikli ROI"]


def traces(book, passages, expected):
    pass_header = ["Video", "Işık", "Açı (°)", "Baskı sırası", "Baskı türü", "Yöntem", "İlk tam görünür kare",
                   "İlk doğru kare", "İlk doğru okuma (video ms)", "Doğru ROI", "Yanlış ROI", "İyileştirme çağrısı",
                   "ROI CPU (ms)", "ROI duvar (ms)"]
    pass_sheet = make_sheet(book, "Baskı Geçişleri", pass_header, [56, 18, 12, 14, 25, 37] + [19] * 8)
    fields = ("Son aşama", "Doğru", "Yanlış", "İyileştirme çağrısı", "CPU (ms)", "Duvar (ms)", "Çıktı (hex)")
    frame_header = ["Video", "Işık", "Açı (°)", "Baskı sırası", "Kare", "Beklenen bayt (hex)",
                    *[f"{method} / {field}" for method in METHODS for field in fields]]
    frame_sheet = make_sheet(book, "QR Bölgesi Kareleri", frame_header, [56, 18, 12, 14, 11, 29] + [20] * (len(METHODS)*len(fields)))
    for ref, series in passages:
        _, light, angle, order, kind, video, first, *_ = ref
        wanted = expected[video.split("_")[2]]
        for i, method in enumerate(METHODS):
            scores = [row[i+2] for row in series]
            correct, latency = passage_outcome(ref, series, i)
            pass_sheet.append([video, light, angle, order, kind, method, first, min(correct, default=None), latency,
                               len(correct), sum(s[1] for s in scores), sum(s[3] for s in scores),
                               sum(s[2][0] for s in scores)/1e6, sum(s[2][1] for s in scores)/1e6])
        for frame, _, *scores, stages in series:
            values = [video, light, angle, order, frame, wanted]
            for stage, (hit, wrong, clocks, invoked, symbols) in zip(stages, scores, strict=True):
                values.extend([stage, hit, wrong, invoked, clocks[0]/1e6, clocks[1]/1e6, json.dumps(symbols)])
            frame_sheet.append(values)
    filter_sheet(pass_sheet, len(pass_header), 360*len(METHODS))
    filter_sheet(frame_sheet, len(frame_header), 22801)


def export(args):
    meta, passages, expected, scenes = load_records(args.checkpoints)
    book = Workbook(write_only=True)
    summary = make_sheet(book, "Genel Karşılaştırma", MAIN_HEADER, [42] + [23]*(len(MAIN_HEADER)-1))
    stats = summaries(book, passages)
    for i, method in enumerate(METHODS):
        a, b = stats["Tümü"][i], stats["Loş"][i]
        row = [method, a[1], b[1], a[3], b[3], a[8], b[8], a[9], a[12], b[12], a[6], a[7], b[7], a[5], scenes[i], a[4]]
        append_summary(summary, row, {j: "0.00" for j in range(5,13)}, i == len(METHODS)-1)
        print(row, flush=True)
    filter_sheet(summary, len(MAIN_HEADER), len(METHODS))
    traces(book, passages, expected)
    notes = make_sheet(book, "Yöntem ve Kaynaklar", ["Başlık", "Açıklama"], [31, 122])
    for row in (
        ("Deney", "72 video, 360 baskı geçişi, 22.801 tam görünür ROI. Tablo I ve II’nin altı ZXing-C++ yapılandırması."),
        ("Zamanlama", "Her yöntem için önişleme ve çözme zincirinin tek çağrısı bağımsız ölçüldü. ROI başına yöntem sırası döndürüldü. "
         "Sahne kararı gerekiyorsa kare başına bir kez ölçüldü ve o karedeki uygun ROI’lere yansıtıldı."),
        ("Loşluk denetimi", "Koşullu üç zincir aynı 256 kutulu histogramla ve gerektiğinde hesaplanan sahne kararıyla ölçüldü. "
         "Sahne için 160 px, ROI için en çok 480 px uzun kenar. Medyan ≤80 ve P90 ≤135. Sahne ve özgün ROI koşulu birlikte sağlamalıdır."),
        ("Koşul ayrımı", "Her ışıkta LIME, özgün ve CLAHE okumaları boş kaldığında parlaklık denetimi yapmadan çalışır. "
         "Loşta LIME ve loşta Retinex, özgün renkli ROI’den iyileştirme üretir."),
        ("Ölçüm sınırları", "Çıkarılmış ROI’lerde önişleme, çözme ve varsa loşluk denetimi ölçüldü. Video okuma, tam karede ROI tespiti, "
         "ROI çıkarımı, model yükleme, puanlama ve raporlama sürenin dışındadır."),
        ("P90 tanımı", "Başarıdan bağımsız, değerlendirilen ROI’lerin CPU sürelerinin 90. yüzdeliği. İlk doğru okuma ise ilk tam görünür kareden "
         "ilk doğru kareye kadar geçen nominal 30 FPS video zamanıdır."),
        ("Doğrulama", "Altı yöntem için tüm QR bölgesi anahtarları, döndürülen ham içerik baytları ve iyileştirme kararları tarihsel kayıtlarla eşleşti. "
         "Arşiv süreleri yeni ölçümlere aktarılmadı."),
        ("Donanım", f"{meta['cpu_model']} | tek video çalışanı, mantıksal CPU {meta['cpu']}"),
        ("Yazılım", json.dumps(meta["environment"], ensure_ascii=False)),
        ("Komut", meta["command"]),
        ("Kaynaklar", json.dumps(meta["inputs"], ensure_ascii=False)),
        ("Sağlama değerleri", json.dumps(meta["sha256"], ensure_ascii=False)),
    ):
        notes.append(row)
    temporary = args.output.with_suffix(".tmp.xlsx")
    book.save(temporary)
    check = load_workbook(temporary, read_only=True, data_only=True)
    try:
        if sum(1 for _ in check["Genel Karşılaştırma"].values) != 1+len(METHODS):
            raise ValueError("The run summary is incomplete.")
        if sum(1 for _ in check["Baskı Geçişleri"].values) != 1+360*len(METHODS):
            raise ValueError("The passage workbook is incomplete.")
    finally:
        check.close()
    temporary.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new workbook path.")
    export(args)


if __name__ == "__main__":
    main()
