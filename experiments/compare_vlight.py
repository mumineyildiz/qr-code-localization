"""Compare VLight with the existing rotation reader and its Retinex + U-Net retry."""

from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from compare_chen_low_light import experiment_parser, measure_readings, score, summarize
from compare_rotation import LIGHTS, SUMMARY_HEADERS, measure_all as measure_corpus, paired, verify_reference
from qr_kod_asil_okuma_v2_dondurme import ROTATIONS, RotationReader
from qr_kod_asil_okuma_v2_vlight import VLightReader


METHODS = ("V2 + döndürme + Retinex/U-Net", "V2 + döndürme + VLight")
HEADERS = [*SUMMARY_HEADERS[:-1], "Loş yeniden denemesi", "Uygulanan iyileştirme", "Son aşamada doğru kare"]
VLIGHT_NOTES = (
    ("Kaynak", "Zhou ve ark. (2024), Real-time low-light video enhancement on smartphones, doi:10.1007/s11554-024-01532-7. Eşitlik 10–12 ve 256 seviyeli tablo. Yazarların PhyCV uygulamasıyla aynı dönüşüm."),
    ("Seçilen parametre", "BGR görüntünün HSV-V ortalaması, [0,1] ölçeğinde 0,40'ın altındaysa v = 1 − ortalama V/0,40 kullanılır. Sonuç BGR'ye, ardından griye çevrilir."),
)


def make_readers():
    return RotationReader(model_threads=1), VLightReader()


def measure_frame(readers, image, half, payload, context):
    dark, gate_ms, regions = context
    before = [reader.attempts for reader in readers]
    enhanced_before = readers[1].enhanced_frames
    scores = []
    rotated_hits = []
    for reader in readers:
        readings, elapsed = measure_readings(reader, image, half, scene_dark=dark)
        correct_methods = {r.method for r in readings if r.payload == payload}
        scores.append((bool(correct_methods), any(r.payload != payload for r in readings),
                       elapsed + gate_ms / regions, reader.retry_method in correct_methods))
        rotated_hits.append(tuple(method in correct_methods for _, method in ROTATIONS))
    retries = tuple(reader.attempts > count for reader, count in zip(readers, before))
    applied = readers[1].enhanced_frames > enhanced_before
    assert retries[0] == retries[1] and (not retries[0] or dark)
    assert rotated_hits[0] == rotated_hits[1]
    assert not applied or retries[1]
    assert not scores[1][3] or applied
    return (*scores, rotated_hits[0], applied, retries)


def measure_all(args):
    passages = measure_corpus(args, reader_factory=make_readers, frame_measurement=measure_frame)
    verify_reference(passages, args.adaptive_reference, frame_columns=(5, 7, 15))
    return passages


def summary(passages, i, methods=METHODS):
    frames = [row for _, series in passages for row in series]
    attempted = sum(row[6][i] for row in frames)
    applied = sum(row[5] for row in frames) if i else attempted
    return [*summarize(passages, i, methods), attempted, applied, sum(row[i + 2][3] for row in frames)]


def stage_contribution(passages):
    frames = [row for _, series in passages for row in series]
    prior_stage_frames = sum(row[2][0] and not row[2][3] for row in frames)
    prior_stage_passages = sum(any(r[2][0] and not r[2][3] for r in series) for _, series in passages)
    last_stage_only = [
        sum(any(row[i + 2][0] for row in series) and not any(row[2][0] and not row[2][3] for row in series)
            for _, series in passages)
        for i in range(2)
    ]
    return [prior_stage_passages, prior_stage_frames, *last_stage_only]


def save_workbook(path, passages, *, first="Retinex/U-Net", second="VLight", method_notes=VLIGHT_NOTES):
    methods = (f"V2 + döndürme + {first}", f"V2 + döndürme + {second}")
    workbook = Workbook()
    overview = workbook.active
    overview.title = "Işık Koşuluna Göre"
    overview.append(["Çekim koşulu", *HEADERS])
    effects = workbook.create_sheet("Eşleştirilmiş Fark")
    effects.append(["Çekim koşulu", f"{second} ile ek geçiş", f"{second} ile kaybedilen geçiş", "Ek doğru kare",
                    "Kaybedilen doğru kare", "Ortak geçiş", "Daha erken ilk okuma", "Aynı ilk okuma",
                    "Daha geç ilk okuma", "Medyan süre farkı (ms)"])
    stages = workbook.create_sheet("İyileştirme Katkısı")
    stages.append(["Çekim koşulu", "V2 ve döndürmeyle doğru geçiş", "V2 ve döndürmeyle doğru kare",
                   f"{first} ile ek geçiş", f"{second} ile ek geçiş"])
    groups = workbook.create_sheet("Baskı ve Çekim Açısı")
    groups.append(["Çekim koşulu", "Gruplama", "Değer", *HEADERS])
    details = workbook.create_sheet("Geçişler")
    details.append(["QR", "Işık", "Çekim açısı (°)", "Baskı sırası", "Baskı koşulu", "Video",
                    "İlk tam görünür kare", "Son tam görünür kare", "Baskı-kare", f"{first} sonucu",
                    f"{second} sonucu", f"{first} doğru kare", f"{second} doğru kare", f"{first} ilk doğru kare",
                    f"{second} ilk doğru kare", f"{first} ilk okuma (ms)", f"{second} ilk okuma (ms)",
                    f"{first} yanlış içerik", f"{second} yanlış içerik", "Loş yeniden denemesi", f"{second} uygulandı",
                    f"{first} son aşamada doğru", f"{second} son aşamada doğru"])
    frames = workbook.create_sheet("Baskı Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Loş sahne", f"{first} doğru", f"{second} doğru",
                   f"{first} yanlış içerik", f"{second} yanlış içerik", f"{first} ROI CPU (ms)",
                   f"{second} ROI CPU (ms)", "Loş yeniden denemesi", f"{second} uygulandı", "180° doğru", "90° doğru",
                   f"{first} son aşamada doğru", f"{second} son aşamada doğru"])
    notes = workbook.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])
    for row in [
        *method_notes,
        ("Akış", f"Her iki okuyucu aynı V2, 180° ve 90° saat yönü aşamalarını çalıştırır. Bunlar sonuçsuzsa ve sahne ile QR bölgesi loşsa son adımda iki okuyucu sırasıyla {first} ve {second} uygular."),
        ("Veri", "72 video, 360 baskı geçişi ve 22.801 tam görünür baskı-kare. QR bölgeleri, görünürlük aralıkları ve beklenen QR baytları önceki deneyle aynı. Önceki okuyucunun doğru/yanlış okumaları ve loş yeniden denemeleri kare bazında doğrulandı."),
        ("İlk doğru okuma", f"İlk tam görünür kare ile ilk doğru okuma arasındaki süre 30 FPS kullanılarak hesaplandı. Süre farkında negatif değer {second} yönteminin daha erken okuduğunu gösterir."),
        ("İşlem süresi", "Tek iş parçacığında QR bölgesi CPU süresi. Video okuma ve bölge kırpma hariç. Tam kamera karesinin aydınlık kararı, o karedeki görünür bölgeler arasında paylaştırıldı."),
    ]:
        notes.append(row)

    for label in ("Tümü", *LIGHTS):
        subset = passages if label == "Tümü" else [p for p in passages if p[0][1] == label]
        for i in range(2):
            row = [label, *summary(subset, i, methods)]
            overview.append(row)
            print(row, flush=True)
        pair_row = [label, *paired(subset)]
        stage_row = [label, *stage_contribution(subset)]
        effects.append(pair_row)
        stages.append(stage_row)
        print("Eşleştirme", pair_row, "İyileştirme", stage_row, flush=True)

    grouped = defaultdict(list)
    for ref, series in passages:
        for label, value in (("Çekim açısı (°)", ref[2]), ("Baskı", ref[4])):
            grouped[(ref[1], label, value)].append((ref, series))
        base, new = score((ref, series), 0), score((ref, series), 1)
        details.append([*ref, "Okundu" if base[2] else "Okunamadı", "Okundu" if new[2] else "Okunamadı",
                        base[2], new[2], base[0], new[0], base[1], new[1], base[3], new[3],
                        sum(row[6][0] for row in series), sum(row[5] for row in series),
                        sum(row[2][3] for row in series), sum(row[3][3] for row in series)])
        for frame, context, old_read, new_read, rotated, applied, attempted in series:
            frames.append([ref[5], ref[3], frame, context[0], old_read[0], new_read[0], old_read[1], new_read[1],
                           old_read[2], new_read[2], attempted[0], applied, *rotated, old_read[3], new_read[3]])
    for key, subset in grouped.items():
        for i in range(2):
            groups.append([*key, *summary(subset, i, methods)])

    for sheet in workbook:
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        sheet.sheet_view.showGridLines = False
        sheet.row_dimensions[1].height = 48
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            sheet.column_dimensions[get_column_letter(cell.column)].width = 23
    for sheet, columns, pattern in ((overview, (6, 9), "0.00%"), (groups, (8, 11), "0.00%"),
                                    (overview, (11, 12, 13), "0.00"), (groups, (13, 14, 15), "0.00"),
                                    (effects, (10,), "0.00"), (details, (16, 17), "0.00"), (frames, (9, 10), "0.00")):
        for column in columns:
            for row in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
                row[0].number_format = pattern
    for sheet, column in ((overview, "B"), (groups, "D"), (details, "F"), (frames, "A")):
        sheet.column_dimensions[column].width = 44
    notes.column_dimensions["B"].width = 120
    for cell in list(notes["B"])[1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[cell.row].height = 47

    temporary = path.with_suffix(".tmp.xlsx")
    workbook.save(temporary)
    check = load_workbook(temporary, read_only=True)
    try:
        assert check["Geçişler"].max_row == 361 and check["Baskı Kareleri"].max_row == 22802
    finally:
        check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--adaptive-reference", required=True, type=Path, help="Previous rotation results")
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    save_workbook(args.output, measure_all(args))


if __name__ == "__main__":
    main()
