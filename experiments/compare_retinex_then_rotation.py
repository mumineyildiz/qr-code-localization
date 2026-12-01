"""Compare adaptive Retinex with adaptive Retinex followed by a rotation retry."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from openpyxl import load_workbook

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video
from compare_rotation import frame_context, measure_frame, save_workbook as save_comparison
from qr_kod_asil_okuma_v2_retinex_sonra_dondurme import AdaptiveRetinexReader, RetinexThenRotationReader


def make_readers():
    return AdaptiveRetinexReader(model_threads=1), RetinexThenRotationReader(model_threads=1)


def measure_all(args):
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    previous = load_workbook(args.retinex_reference, read_only=True, data_only=True)
    try:
        reference = {(row[5], row[3]): row for row in previous["Geçişler"].iter_rows(min_row=2, values_only=True)
                     if row[9] == "V2 + Retinex"}
        reference_frames = {(row[0], row[1], row[2]): (row[8], row[9], row[3])
                            for row in previous["Baskı Kareleri"].iter_rows(min_row=2, values_only=True)}
    finally:
        previous.close()
    assert len(reference) == 120 and len(reference_frames) == 6531

    # In unrelated lighting conditions the adaptive Retinex reader stays on V2.
    retinex_jobs = []
    for index, name, refs in jobs:
        target = []
        for ref in refs:
            row = list(ref)
            if ref[1] == "Loş":
                old = reference[name, ref[3]]
                assert ref[:9] == old[:9]
                row[10], row[11], row[13] = old[11], old[12], old[13]
            target.append(tuple(row))
        retinex_jobs.append((index, name, target))

    measure = partial(measure_video, dataset=args.dataset, payloads=payloads, make_readers=make_readers,
                      measure_frame=measure_frame, frame_context=frame_context)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(measure, job): (job[0], job[1]) for job in retinex_jobs}
        for future in as_completed(pending):
            index, name = pending[future]
            results[index] = future.result()
            print(f"{len(results)}/72 {name}", flush=True)
    passages = [item for index in sorted(results) for item in results[index]]
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    for ref, series in passages:
        if ref[1] == "Loş":
            for index, _, base, _, _, _, attempts in series:
                assert (base[0], base[1], attempts[0]) == reference_frames.pop((ref[5], ref[3], index))
        assert all(row[6][0] == row[6][1] for row in series)
    assert not reference_frames
    return passages


def save_workbook(path, passages):
    notes = (
        ("Karşılaştırılan akışlar", "İki okuyucu önce Pyzbar V2'yi kullanır. Sonuç yoksa ve düşük parlaklık koşulu sağlanıyorsa mevcut öğrenilmiş Retinex aydınlatmasını uygular. Adaptif Retinex okuyucusunun loş kare sonuçları önceki Excel ile doğrulandı."),
        ("Döndürme sırası", "Yeni okuyucu, mevcut görüntüde sonuç çıkmazsa önce 180°, sonra aynı görüntüyü 90° saat yönünde döndürür. Loş aydınlatma uygulandığında döndürülen görüntü Retinex çıktısı, diğer karelerde özgün gri görüntüdür."),
        ("Sahne kapısı", "Tam kare loşluk ölçümü medyan ≤80 ve P90 ≤135 kullanır. QR bölgesi sınamasında bölgenin aynı eşikleri sağlaması beklenir. Modelin yalnız aydınlatma katmanı kullanılır."),
    )
    save_comparison(path, passages, methods=("V2 + adaptif Retinex", "V2 + adaptif Retinex → döndürme"),
                    enhancement="Retinex", flow_notes=notes)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--retinex-reference", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    save_workbook(args.output, measure_all(args))


if __name__ == "__main__":
    main()
