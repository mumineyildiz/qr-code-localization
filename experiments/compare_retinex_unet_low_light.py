"""Compare the two stages of the Ma-inspired model on the existing 24-video split."""

from collections import defaultdict
from functools import partial
from hashlib import sha256

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import torch

from compare_chen_low_light import experiment_parser, measure_reader, median, run_experiment, score, summarize
from qr_kod_asil_okuma_v2 import PyzbarReader
from qr_kod_asil_okuma_v2_retinex_unet import RetinexReader, WEIGHTS
from qr_pyzbar_region_retry import RegionDetector


METHODS = ("Pyzbar V2", "V2 + Retinex", "V2 + Retinex ve U-Net")
SUMMARY_HEADERS = ["Yöntem", "Geçiş", "Okundu", "Okunamadı", "Geçiş başarısı", "Baskı-kare",
                   "Doğru baskı-kare", "Doğru kare oranı", "Yanlış içerikli kare", "Medyan ilk okuma (ms)",
                   "Medyan ROI CPU (ms)", "p95 ROI CPU (ms)", "Ek işlem denenen kare"]


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def make_readers(weights):
    baseline = PyzbarReader()
    baseline.detector = RegionDetector(baseline.detector)
    return baseline, RetinexReader(False, weights), RetinexReader(True, weights)


def measure_frame(readers, image, half, payload):
    before = readers[1].attempts, readers[2].attempts
    scores = [measure_reader(reader, image, half, payload) for reader in readers]
    attempts = readers[1].attempts - before[0], readers[2].attempts - before[1]
    if attempts[0] != attempts[1] or (scores[0][0] and not scores[2][0]):
        raise AssertionError("The two retries must use the same decision and preserve V2 reads")
    return *scores, attempts[0]


def summary(passages, i):
    attempts = sum(frame[5] for _, series in passages for frame in series) if i else None
    return [*summarize(passages, i, METHODS), attempts]


def paired_results(passages, first, second):
    gains = losses = frame_gains = frame_losses = 0
    deltas = []
    for passage in passages:
        before = score(passage, first)[1]
        after = score(passage, second)[1]
        if before is None and after is not None:
            gains += 1
        if before is not None and after is None:
            losses += 1
        if before is not None and after is not None:
            deltas.append(after - before)
        for frame in passage[1]:
            base_hit, other_hit = frame[first + 2][0], frame[second + 2][0]
            frame_gains += other_hit and not base_hit
            frame_losses += base_hit and not other_hit
    return [METHODS[first], METHODS[second], gains, losses, frame_gains, frame_losses,
            len(deltas), sum(d < 0 for d in deltas), sum(d == 0 for d in deltas),
            sum(d > 0 for d in deltas), median(deltas)]


def save_workbook(path, passages, weights):
    wb = Workbook()
    overview = wb.active
    overview.title = "Genel"
    overview.append(SUMMARY_HEADERS)
    grouped = wb.create_sheet("Baskı ve Açı")
    grouped.append(["Gruplama", "Koşul", *SUMMARY_HEADERS])
    paired = wb.create_sheet("Eşleştirilmiş Fark")
    paired.append(["Temel", "Karşılaştırma", "Yeni okunan geçiş", "Kaybedilen geçiş",
                   "Ek doğru kare", "Kaybedilen doğru kare", "Ortak okunan geçiş", "Erken ilk okuma",
                   "Aynı ilk okuma", "Geç ilk okuma", "Medyan süre farkı (ms)"])
    details = wb.create_sheet("Geçişler")
    details.append(["QR", "Işık", "Açı (°)", "Baskı sırası", "Baskı koşulu", "Video", "İlk tam görünür kare",
                    "Son tam görünür kare", "Baskı-kare", "Yöntem", "Sonuç", "Doğru kare", "Yanlış içerikli kare",
                    "İlk doğru kare", "İlk doğru okumaya süre (ms)", "Yeniden denemeyle doğru kare",
                    "V2 ile okunamayan geçiş şimdi okundu", "Ek işlem denenen kare"])
    frames = wb.create_sheet("Baskı Kareleri")
    frames.append(["Video", "Baskı sırası", "Kare", "Ek işlem denendi",
                   *[f"{name} {metric}" for name in METHODS for metric in
                     ("doğru", "yanlış içerik", "ROI CPU (ms)", "yeniden denemeyle doğru")]])
    notes = wb.create_sheet("Yöntem")
    notes.append(["Alan", "Açıklama"])

    for i in range(len(METHODS)):
        row = summary(passages, i)
        overview.append(row)
        print(row, flush=True)
    for label, index in (("Baskı", 4), ("Açı (°)", 2)):
        groups = defaultdict(list)
        for p in passages:
            groups[p[0][index]].append(p)
        for key, group in groups.items():
            for i in range(len(METHODS)):
                grouped.append([label, key, *summary(group, i)])
    for first, second in ((0, 1), (0, 2), (1, 2)):
        row = paired_results(passages, first, second)
        paired.append(row)
        print(row, flush=True)

    for passage in passages:
        ref, series = passage
        baseline_first = score(passage, 0)[0]
        attempts = sum(frame[5] for frame in series)
        for i, name in enumerate(METHODS):
            first, latency, correct, wrong = score(passage, i)
            details.append([*ref, name, "Okundu" if first is not None else "Okunamadı", correct, wrong, first, latency,
                            sum(frame[i + 2][3] for frame in series), bool(i and baseline_first is None and correct),
                            attempts if i else None])
        for frame, _, base, retinex, unet, attempted in series:
            frames.append([ref[5], ref[3], frame, bool(attempted), *base, *retinex, *unet])

    metadata = torch.load(weights, map_location="cpu", weights_only=True)
    psnr = ", ".join(f"{value:.2f}" for value in metadata["eval_psnr"])
    parameter_count = sum(value.numel() for value in metadata["model"].values())
    for field, text in [
        ("Kaynak", "Ma ve ark. (2025), Bölüm 3.1, doi:10.1088/1361-6501/ad9627. Bu deney kendi eğittiğimiz, aydınlatma kılavuzlu dikkat içeren küçük bir Retinex ve U-Net uyarlaması kullanır."),
        ("Mimari", f"{parameter_count} parametre. İki 5×5 derinlik bazlı evrişim ve RGB kazanç haritası. Tek aşağı örneklemeli U-Net, aydınlatma koşullu dikkat ve artık düzeltme."),
        ("Eğitim", f"{metadata['dataset']} our485, {metadata['steps']} Adam adımı, {metadata['patch_size']}×{metadata['patch_size']} yama, yığın boyutu {metadata['batch_size']}, tohum {metadata['seed']}. Son çıkış MAE ve 0,25 ağırlıklı ara çıkış MAE. QR videoları eğitimde kullanılmadı."),
        ("LOL-v1 eval15", f"Görüntü başı ortalama PSNR (dB), sırayla giriş, Retinex ve Retinex + U-Net için {psnr}. Bütün 15 görüntü eğitim dışında tutuldu."),
        ("Ağırlık SHA-256", sha256(weights.read_bytes()).hexdigest()),
        ("QR deneyi", "24 loş video, 120 baskı geçişi, 6.531 tam görünür baskı-kare. Aynı ROI, görünürlük penceresi ve doğrulanmış QR baytları. V2 sonuçları önceki Excel ile kare sayısı, ilk kare ve yanlış içerik açısından eşleşti."),
        ("Yeniden deneme", "V2 bir sonuç döndürmezse ve piksel medyanı ≤80 ile 90. yüzdelik ≤135 ise aydınlatma uygulanır. İki varyant da iyileştirilmiş gri görüntüde Pyzbar, ardından gerekirse konum bulma ve perspektif düzeltme çalıştırır."),
        ("İlk okuma süresi", "İlk tam görünür kareden ilk doğru kareye kadar 30 FPS üzerinden. ROI CPU süresi ayrıdır ve video girişi ile kırpmayı içermez."),
    ]:
        notes.append([field, text])

    for ws in wb:
        ws.freeze_panes = "B2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        ws.row_dimensions[1].height = 40
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="173C54")
            cell.font = Font(bold=True, color="FFFFFF")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[get_column_letter(cell.column)].width = 23
    for ws, columns, format_code in (
        (overview, (5, 8), "0.00%"), (grouped, (7, 10), "0.00%"),
        (overview, (10, 11, 12), "0.00"), (grouped, (12, 13, 14), "0.00"),
        (paired, (11,), "0.00"), (details, (15,), "0.00"), (frames, (7, 11, 15), "0.00"),
    ):
        for col in columns:
            for row in ws.iter_rows(min_row=2, min_col=col, max_col=col):
                row[0].number_format = format_code
    for ws, col in ((overview, "A"), (grouped, "C"), (details, "F"), (frames, "A")):
        ws.column_dimensions[col].width = 43
    notes.column_dimensions["B"].width = 110
    for cell in list(notes["B"])[1:]:
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        notes.row_dimensions[cell.row].height = 45
    temporary = path.with_suffix(".tmp.xlsx")
    wb.save(temporary)
    check = load_workbook(temporary, read_only=True)
    assert check["Geçişler"].max_row == 361 and check["Baskı Kareleri"].max_row == 6532
    check.close()
    temporary.replace(path)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--weights", type=type(WEIGHTS), default=WEIGHTS)
    args = parser.parse_args()
    if args.output.exists() or not args.weights.is_file() or args.workers < 1:
        parser.error("Use a new --output, existing --weights and positive --workers")
    passages = run_experiment(args, make_readers=partial(make_readers, args.weights),
                              measure_frame=measure_frame, initializer=init_worker)
    save_workbook(args.output, passages, args.weights)


if __name__ == "__main__":
    main()
