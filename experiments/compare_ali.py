"""Compare the published Ali enhancement with Zhou's VLight on 72 videos."""

from pathlib import Path

from compare_chen_low_light import experiment_parser
from compare_rotation import measure_all as measure_corpus, verify_reference
from compare_vlight import VLIGHT_NOTES, measure_frame, save_workbook as save_comparison
from qr_kod_asil_okuma_v2_ali import AliReader
from qr_kod_asil_okuma_v2_vlight import VLightReader


def make_readers():
    return VLightReader(), AliReader()


def measure_all(args):
    passages = measure_corpus(args, reader_factory=make_readers, frame_measurement=measure_frame)
    verify_reference(passages, args.adaptive_reference, frame_columns=(5, 7, 10))
    return passages


def save_workbook(path, passages):
    notes = (
        *VLIGHT_NOTES,
        ("Ali kaynağı", "Ali ve ark. (2020), Exposure versus contrast enhancement in low-light 4k videos, doi:10.1007/s11760-020-01714-3, Bölüm 3.3, Eşitlik 13–16."),
        ("Ali uygulaması", "HSV-V kanalı [0,1] ölçeğinde üç seviyeli Laplasyen piramidine ayrılır. Yerel kontrast ve pozlama için tau = max(0,15, ortalama V). İmzalı kontrast ara değerleri korunur, yalnız nihai çıktı [0,1] aralığına kırpılır. Makaledeki denklemler, eski C++ örneğindeki üstel düzenleyici yerine kullanıldı."),
    )
    save_comparison(path, passages, first="VLight (Zhou)", second="Ali", method_notes=notes)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--vlight-reference", required=True, type=Path, dest="adaptive_reference")
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    save_workbook(args.output, measure_all(args))


if __name__ == "__main__":
    main()
