"""Evaluate rotation as the final retry in the CLAHE and adaptive Retinex pipeline."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from openpyxl import load_workbook

from compare_chen_low_light import experiment_jobs, experiment_parser, measure_video
from compare_rotation import frame_context, measure_frame, save_workbook, verify_reference
from qr_kod_asil_okuma_v2_clahe_retinex_dondurme import CLAHERetinexReader, CLAHERetinexRotationReader


METHODS = ("V2 → CLAHE → loşta Retinex", "V2 → CLAHE → loşta Retinex → döndürme")
COMBINED_REFERENCE = Path(__file__).resolve().parent / "results" / "72_video_qr_clahe_retinex_karsilastirmasi.xlsx"
FLOW_NOTES = (
    ("İşlem sırası", "Pyzbar V2 çalışır. İçerik çıkmazsa CLAHE, ardından sahne ve QR bölgesi loşsa özgün bölgeye Retinex uygulanır. Yalnızca önceki denemeler bir içerik döndürmezse döndürme çalışır."),
    ("Döndürülen görüntü", "Varsa Retinex çıktısı, diğer durumlarda CLAHE çıktısı önce 180°, sonra aynı görüntüden 90° saat yönünde döndürülür."),
    ("Zamanlama", "İki sürüm normal okuma girişinden ayrı ayrı çağrıldı. Model kurulum süresi ölçüm öncesine alındı. Tam kare ışık kararının CPU maliyeti iki sürümün sürelerine aynı şekilde paylaştırıldı."),
)


def make_readers():
    readers = CLAHERetinexReader(model_threads=1), CLAHERetinexRotationReader(model_threads=1)
    for reader in readers:
        reader.get_enhancer()
    return readers


def measure_all(args):
    jobs, payloads = experiment_jobs(args, only_light=None)
    assert len(jobs) == 72
    previous = load_workbook(args.combined_reference, read_only=True, data_only=True)
    try:
        references = {(row[5], row[3]): row for row in previous["Geçişler"].iter_rows(min_row=2, values_only=True)
                      if row[9] == METHODS[0]}
        header = next(previous["Baskı Kareleri"].values)
        frame_columns = tuple(header.index(f"{METHODS[0]} / {key}")
                              for key in ("doğru", "yanlış içerik", "Retinex"))
    finally:
        previous.close()
    assert len(references) == 360

    adjusted_jobs = []
    for index, name, originals in jobs:
        records = []
        for original in originals:
            reference = references.pop((name, original[3]))
            assert reference[:9] == original[:9]
            record = list(original)
            record[10], record[11], record[13] = reference[13], reference[14], reference[11]
            records.append(tuple(record))
        adjusted_jobs.append((index, name, records))
    assert not references

    run = partial(measure_video, dataset=args.dataset, payloads=payloads, make_readers=make_readers,
                  measure_frame=measure_frame, frame_context=frame_context)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, job): job for job in adjusted_jobs}
        for future in as_completed(futures):
            index, name, _ = futures[future]
            results[index] = future.result()
            print(f"{len(results)}/72 {name}", flush=True)
    passages = [passage for index in sorted(results) for passage in results[index]]
    assert len(passages) == 360 and sum(len(series) for _, series in passages) == 22801
    verify_reference(passages, args.combined_reference, frame_columns=frame_columns)
    for ref, series in passages:
        for frame, _, baseline, _, tried, hits, retinex in series:
            assert retinex[0] == retinex[1], (ref[5], ref[3], frame)
            assert not tried[0] or not baseline[0], (ref[5], ref[3], frame)
            assert not tried[1] or (tried[0] and not hits[0]), (ref[5], ref[3], frame)
    return passages


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--combined-reference", type=Path, default=COMBINED_REFERENCE)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Use a new output path and a positive number of workers")
    save_workbook(args.output, measure_all(args), methods=METHODS, enhancement="Retinex", flow_notes=FLOW_NOTES,
                  total_cpu=True)


if __name__ == "__main__":
    main()
