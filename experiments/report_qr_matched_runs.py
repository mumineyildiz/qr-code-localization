"""Aggregate matched timing runs and independently validate the recorded QR bytes."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
from openpyxl import Workbook, load_workbook

from benchmark_qr_matched_runs import METHODS
from report_zxing_single_run import append_summary, filter_sheet, make_sheet


GROUPS = ("Tümü", "Loş")
REPEAT_HEADER = ["Tekrar", "Işık", "Yöntem", "Geçiş", "Doğru geçiş", "ROI", "Doğru ROI", "Yanlış ROI",
                 "İyileştirme çağrısı", "Toplam CPU (s)", "Toplam duvar (s)", "ROI CPU medyan (ms)",
                 "ROI CPU P90 (ms)", "ROI CPU P95 (ms)", "ROI duvar medyan (ms)", "ROI duvar P95 (ms)",
                 "Kamera karesi CPU medyan (ms)", "Kamera karesi CPU P95 (ms)", "İlk doğru okuma P90 (video ms)"]
SUMMARY_HEADER = ["Işık", "Yöntem", "Tam tekrar", "Doğru geçiş (ilk tekrar)", "Doğru ROI (ilk tekrar)",
                  "Yanlış ROI (ilk tekrar)", "İyileştirme çağrısı (ilk tekrar)", "Toplam CPU ortalama (s)",
                  "Toplam CPU SS (s)", "Toplam duvar ortalama (s)", "Toplam duvar SS (s)", "ROI CPU medyan (ms)",
                  "ROI CPU P90 (ms)", "ROI CPU P95 (ms)", "ROI duvar medyan (ms)", "ROI duvar P95 (ms)",
                  "Kamera karesi CPU medyan (ms)", "Kamera karesi CPU P95 (ms)",
                  "İlk doğru okuma P90 (ilk tekrar, video ms)"]


@dataclass
class Observations:
    passages: int = 0
    correct: int = 0
    wrong: int = 0
    calls: int = 0
    cpu: list = field(default_factory=list)
    wall: list = field(default_factory=list)
    frames: dict = field(default_factory=lambda: defaultdict(float))
    first: list = field(default_factory=list)

    def register_roi(self, frame, score):
        _, hit, wrong, clocks, triggered, _ = score
        cpu, wall = clocks
        self.correct += hit
        self.wrong += wrong
        self.calls += triggered
        self.cpu.append(cpu)
        self.wall.append(wall)
        self.frames[frame] += cpu

    def add(self, later):
        self.passages += later.passages
        self.correct += later.correct
        self.wrong += later.wrong
        self.calls += later.calls
        self.cpu.extend(later.cpu)
        self.wall.extend(later.wall)
        self.frames.update(later.frames)
        self.first.extend(later.first)

    def latency(self):
        return [*percentiles(self.cpu, (50, 90, 95), 1e6), *percentiles(self.wall, (50, 95), 1e6),
                *percentiles(list(self.frames.values()), (50, 95), 1e6),
                None if not self.first else float(np.percentile(self.first, 90))]


def percentiles(observations, q, divisor):
    return [float(x) / divisor for x in np.percentile(observations, q)]


def load_iteration(folder, iteration, meta, expected, seen_roi, seen_pass, pass_sheet, video_sheet, methods):
    results = {g: [Observations() for _ in methods] for g in GROUPS}
    repeat_pass = set()
    repeat_roi = set()
    signatures = [sha256() for _ in methods]
    for index, video in enumerate(meta["videos"]):
        with gzip.open(folder / f"{index:02}.json.gz", "rt", encoding="utf-8") as f:
            doc = json.load(f)
        if (doc["iteration"], doc["index"], doc["video"], doc["cpu"], len(doc["passes"])) != (
            iteration, index, video, meta["cpu"], 5
        ):
            raise ValueError(f"Invalid provenance for {video} in iteration {iteration}")
        data = [Observations() for _ in methods]
        light = doc["passes"][0][0][1]
        for ref, series in doc["passes"]:
            _, lighting, angle, order, kind, name, first, last, expected_count = ref
            pass_key = video, order
            if pass_key in repeat_pass or lighting != light or name != video or (
                series[0][0], series[-1][0], len(series)
            ) != (first, last, expected_count):
                raise ValueError(f"Invalid reference pass {pass_key}")
            repeat_pass.add(pass_key)
            want = expected[video.split("_")[2]]
            scores_by_method = [[] for _ in methods]
            for frame, *scores in series:
                key = (*pass_key, frame)
                if key in repeat_roi or len(scores) != len(methods):
                    raise ValueError(f"Repeated or incomplete ROI {key}")
                repeat_roi.add(key)
                for m, score in enumerate(scores):
                    stage, hit, wrong, clocks, triggered, raw = score
                    accepted = [payload for payload, _, valid in raw if valid]
                    if (hit, wrong, triggered) != (want in accepted, any(c != want for c in accepted),
                                                    stage in ("LIME", "Retinex")) or min(clocks) <= 0:
                        raise ValueError(f"Invalid byte classification or duration at {(*key, methods[m])}")
                    signatures[m].update(json.dumps([key, stage, hit, wrong, triggered, raw],
                                                     separators=(",", ":")).encode())
                    data[m].register_roi((iteration, video, frame), score)
                    scores_by_method[m].append((frame, score))
            for m, series_m in enumerate(scores_by_method):
                correct_frames = [frame for frame, score in series_m if score[1]]
                first_hit = min(correct_frames, default=None)
                latency = None if first_hit is None else (first_hit-first)*1000/30
                data[m].passages += 1
                if latency is not None:
                    data[m].first.append(latency)
                pass_sheet.append([iteration, video, light, angle, order, kind, methods[m], first, first_hit, latency,
                                  len(correct_frames), sum(s[2] for _,s in series_m), sum(s[4] for _,s in series_m),
                                  sum(s[3][0] for _,s in series_m)/1e6, sum(s[3][1] for _,s in series_m)/1e6])
        for m, d in enumerate(data):
            video_sheet.append([iteration, video, light, methods[m], d.passages, len(d.first), len(d.cpu),
                                d.correct, d.wrong, d.calls, sum(d.cpu)/1e9, sum(d.wall)/1e9, *d.latency()[:7]])
            results["Tümü"][m].add(d)
            if light == "Loş":
                results["Loş"][m].add(d)
    if len(repeat_pass) != 360 or len(repeat_roi) != 22801 or len(results["Loş"][0].cpu) != 6531:
        raise ValueError(f"Unexpected dataset coverage in iteration {iteration}")
    if seen_roi and (repeat_roi != seen_roi or repeat_pass != seen_pass):
        raise ValueError("The physical ROI and pass keys differ across iterations.")
    return results, repeat_roi, repeat_pass, [s.hexdigest() for s in signatures]


def sheet(book, name, columns, first_width=18):
    return make_sheet(book, name, columns, [first_width] + [21]*(len(columns)-1))


def summary_values(group, i, repetitions, repeat_rows, pooled, methods):
    stats = [repeat_rows[t, group, i] for t in repetitions]
    first = stats[0]
    cpu = [r[9] for r in stats]
    wall = [r[10] for r in stats]
    return [group, methods[i], len(stats), first[4], first[6], first[7], first[8], fmean(cpu),
            stdev(cpu) if len(cpu) > 1 else None, fmean(wall), stdev(wall) if len(wall) > 1 else None,
            *pooled[group][i].latency()[:-1], first[-1]]


def timing_pairs(worksheet, repetitions, repeat_rows, methods):
    for group in GROUPS:
        for baseline in ("ZXing-C++", "AdaptLIME-QR"):
            a = methods.index(baseline)
            for b, method in enumerate(methods):
                if a == b:
                    continue
                left = [repeat_rows[t,group,a][9] for t in repetitions]
                right = [repeat_rows[t,group,b][9] for t in repetitions]
                differences = [new-old for old,new in zip(left,right,strict=True)]
                ratios = [new/old for old,new in zip(left,right,strict=True)]
                worksheet.append([group,baseline,method,len(repetitions),fmean(left),fmean(right),fmean(differences),
                                  stdev(differences) if len(differences)>1 else None,fmean(ratios),
                                  stdev(ratios) if len(ratios)>1 else None,min(ratios),max(ratios)])


def anchor_sheets(book, meta, methods, repeats, rows):
    names = ("ZXing-C++", "AdaptLIME-QR")
    columns = ["Işık", "Çapa", "Ana CPU ort. (s)", "Ana CPU SS (s)", "Ablasyon CPU ort. (s)",
               "Ablasyon CPU SS (s)", "Ablasyon / ana", "CPU değişimi (%)"]
    anchors = make_sheet(book, "Çapa Karşılaştırması", columns, [17, 34]+[22]*6)
    ratio_columns = ["Işık", "Deney", "Tekrar", "ZXing-C++ CPU (s)", "AdaptLIME-QR CPU (s)", "AdaptLIME / ZXing"]
    ratios = make_sheet(book, "Çapa Tekrarları", ratio_columns, [17,21,12,27,27,24])
    diagnostics_header = ["Işık", "Ana oran (ortalamalardan)", "Ablasyon oranı (ortalamalardan)",
                          "Oranların oranı", "Bağıl ayrışma (%)", "Ana tekrar oranları ort.", "Ana oran SS",
                          "Ana oran min.", "Ana oran maks.", "Ablasyon tekrar oranları ort.",
                          "Ablasyon oran SS", "Ablasyon oran min.", "Ablasyon oran maks."]
    diagnostics = make_sheet(book, "Çapa Oran Denetimi", diagnostics_header, [17]+[23]*12)
    for group in GROUPS:
        original = [meta["anchor_times"][group][name] for name in names]
        updated = [[rows[r, group, methods.index(name)][9] for r in repeats] for name in names]
        for name, a, b in zip(names, original, updated, strict=True):
            factor = fmean(b)/fmean(a)
            append_summary(anchors,[group,name,fmean(a),stdev(a),fmean(b),stdev(b) if len(b)>1 else None,
                                    factor,100*(factor-1)],{j:"0.0000" for j in range(2,8)},False)
        paired_ratios = []
        ratio_means = []
        for label, times, numbers in (("Ana deney",original,range(1,len(original[0])+1)),
                                      ("Ablasyon",updated,repeats)):
            values = []
            for n, zxing, adapt in zip(numbers,*times,strict=True):
                values.append(adapt/zxing)
                ratios.append([group,label,n,zxing,adapt,values[-1]])
            paired_ratios.extend((fmean(values),stdev(values) if len(values)>1 else None,min(values),max(values)))
            ratio_means.append(fmean(times[1])/fmean(times[0]))
        factor = ratio_means[1]/ratio_means[0]
        append_summary(diagnostics,[group,*ratio_means,factor,100*(factor-1),*paired_ratios],
                       {j:"0.0000" for j in range(1,len(diagnostics_header))},False)
    for sheet, header, count in ((anchors,columns,4),(ratios,ratio_columns,2*(5+len(repeats))),
                                  (diagnostics,diagnostics_header,2)):
        filter_sheet(sheet,len(header),count)


def ablation_sheet(book, folder, meta, methods, rows, repeats):
    correct = {g: [set() for _ in methods] for g in GROUPS}
    first = {g: [{} for _ in methods] for g in GROUPS}
    for index, video in enumerate(meta["videos"]):
        with gzip.open(folder / f"{index:02}.json.gz", "rt", encoding="utf-8") as f:
            record = json.load(f)
        for ref, series in record["passes"]:
            groups = GROUPS if ref[1] == "Loş" else GROUPS[:1]
            p = video, ref[3]
            for frame, *scores in series:
                for i, score in enumerate(scores):
                    if score[1]:
                        for g in groups:
                            correct[g][i].add((*p,frame))
                            first[g][i].setdefault(p,frame)
    columns = ["Işık", "Önce", "Sonra", "Ek geçiş", "Kayıp geçiş", "Ek ROI", "Kayıp ROI", "Ortak geçiş",
               "İlk okuma daha erken", "İlk okuma aynı", "İlk okuma daha geç", "Ort. toplam CPU farkı (s)"]
    result = make_sheet(book, "Ablasyon Farkları", columns, [17,35,35]+[21]*9)
    for group in GROUPS:
        for a, b in ((0,1),(0,2),(1,3),(2,3)):
            original, updated = correct[group][a], correct[group][b]
            left, right = first[group][a], first[group][b]
            common = left.keys() & right.keys()
            deltas = [right[p]-left[p] for p in common]
            total = fmean(rows[r,group,b][9]-rows[r,group,a][9] for r in repeats)
            result.append([group,methods[a],methods[b],len(right.keys()-left.keys()),len(left.keys()-right.keys()),
                           len(updated-original),len(original-updated),len(common),sum(x<0 for x in deltas),
                           deltas.count(0),sum(x>0 for x in deltas),total])
    filter_sheet(result,len(columns),8)


def export(args):
    meta = json.loads((args.checkpoints / "environment.json").read_text())
    methods = METHODS
    if args.anchored_ablation:
        from benchmark_zxing_ablation_anchors import METHODS as ABLATION_METHODS

        if meta.get("study") != "zxing_ablation_anchors":
            raise ValueError("The checkpoint does not belong to the anchored ablation study.")
        methods = ABLATION_METHODS
    if tuple(meta["methods"]) != methods or meta["affinity"] != [meta["cpu"]] or len(meta["videos"]) != 72:
        raise ValueError("Unexpected method set, affinity or dataset in the manifest.")
    total = meta["arguments"]["repetitions"]
    repetitions = [t for t in range(1,total+1) if len(list((args.checkpoints / f"repeat-{t:02}").glob("*.json.gz")))==72]
    if not repetitions or (len(repetitions) != total and not args.allow_partial):
        raise ValueError(f"Only {len(repetitions)}/{total} repetitions are complete.")
    recorded_payloads = meta["arguments"]["payloads"]
    payload_data = (args.payloads or Path(recorded_payloads)).read_bytes()
    if sha256(payload_data).hexdigest() != meta["sha256"][recorded_payloads]:
        raise ValueError("The supplied reference payloads differ from the benchmark inputs.")
    expected = json.loads(payload_data)
    book = Workbook(write_only=True)
    summary = sheet(book, "Genel Karşılaştırma", SUMMARY_HEADER)
    repeat_sheet = sheet(book, "Tekrarlar", REPEAT_HEADER)
    video_header = ["Tekrar", "Video", "Işık", "Yöntem", *REPEAT_HEADER[3:-1]]
    video_sheet = make_sheet(book, "Video Ölçümleri", video_header, [13, 56, 18, 41] + [20]*(len(video_header)-4))
    pass_header = ["Tekrar", "Video", "Işık", "Açı", "Baskı sırası", "Baskı türü", "Yöntem", "İlk tam görünür kare",
                   "İlk doğru kare", "İlk doğru okuma (video ms)", "Doğru ROI", "Yanlış ROI", "İyileştirme çağrısı",
                   "ROI CPU (ms)", "ROI duvar (ms)"]
    pass_sheet = make_sheet(book, "Baskı Geçişleri", pass_header, [13, 56, 18, 12, 14, 24, 41] + [20]*8)
    validation_header = ["Yöntem", "Tarihsel doğru geçiş", "Ortak koşu doğru geçiş", "Tarihsel loş geçiş",
                         "Ortak koşu loş geçiş", "Tarihsel doğru ROI", "Ortak koşu doğru ROI", "Tarihsel loş ROI",
                         "Ortak koşu loş ROI", "Doğruluk sayıları değişen tekrar", "Kare çıktıları değişen tekrar"]
    validation = make_sheet(book, "Eski Sonuçlarla Karşılaştırma", validation_header, [42]+[21]*10)
    pair_header = ["Işık", "Referans", "Karşılaştırılan yöntem", "Tam tekrar", "Referans CPU ort. (s)",
                   "Karşılaştırılan CPU ort. (s)", "Eşleşmiş CPU fark ort. (s)", "Eşleşmiş fark SS (s)",
                   "Eşleşmiş süre oranı ort.", "Süre oranı SS", "En düşük süre oranı", "En yüksek süre oranı"]
    pair_sheet = make_sheet(book, "Eşleştirilmiş CPU Farkı", pair_header, [15,42,42]+[21]*9)
    notes = make_sheet(book,"Yöntem ve Kaynaklar",["Başlık","Açıklama"],[30,125])
    pooled = {g: [Observations() for _ in methods] for g in GROUPS}
    repeat_rows = {}
    signatures = {}
    roi_keys, pass_keys = set(), set()
    for t in repetitions:
        run, roi_keys, pass_keys, signatures[t] = load_iteration(args.checkpoints/f"repeat-{t:02}", t, meta,
                                                                  expected, roi_keys, pass_keys, pass_sheet,
                                                                  video_sheet, methods)
        for group, entries in run.items():
            for i,d in enumerate(entries):
                row = [t, group, methods[i], d.passages, len(d.first), len(d.cpu), d.correct, d.wrong, d.calls,
                       sum(d.cpu)/1e9, sum(d.wall)/1e9, *d.latency()]
                repeat_rows[t,group,i] = row
                repeat_sheet.append(row)
                pooled[group][i].add(d)

    for group in GROUPS:
        for i in range(len(methods)):
            row = summary_values(group, i, repetitions, repeat_rows, pooled, methods)
            append_summary(summary,row,{j:"#,##0.00" for j in range(7,len(row))},methods[i]=="AdaptLIME-QR")
            print(row, flush=True)
    for i, method in enumerate(methods):
        old = meta["table_reference"][method]
        new = [repeat_rows[repetitions[0],key,i][column] for column in (4,6) for key in GROUPS]
        diffs = sum([repeat_rows[t,key,i][column] for column in (4,6) for key in GROUPS] != new for t in repetitions)
        roi_diffs = sum(signatures[t][i] != signatures[repetitions[0]][i] for t in repetitions)
        validation.append([method, *[element for pair in zip(old,new,strict=True) for element in pair], diffs, roi_diffs])
    timing_pairs(pair_sheet,repetitions,repeat_rows,methods)
    for row in (
        ("Kapsam",f"{len(repetitions)}/{total} tamamlanmış tekrar. Her tekrar 72 video, 360 baskı, 22.801 ROI ve {len(methods)} yöntem."),
        ("Zamanlama", "Her zincir tek çağrı olarak ve kendi işlemleriyle ölçüldü. Hesaplanan görüntü veya çözücü çıktısı yöntemler ve tekrarlar arasında paylaşılmadı. ROI başına yöntem sırası döndürüldü."),
        ("Loşluk", "Loşluk koşullu iki zincir aynı hızlı histogramı kullanır. Sahne ve özgün ROI için medyan ≤80 ve P90 ≤135 aranır. Sahne kararı kare başına her yöntem için en çok bir kez hesaplanır ve ilk isteyen ROI’nin süresine yazılır. Kapı nesnesinin oluşturulma süresi o karedeki uygun ROI’lere paylaştırılır."
         if args.anchored_ablation else "Beş koşullu zincir aynı hızlı histogram ve aynı tetikleme kuralını kullandı. Özgün ve CLAHE denemeleri boş kalırsa sahne ile özgün ROI için medyan ≤80 ve P90 ≤135 aranır. Sahne kararı kare içinde aynı yönteme ait ROI’lerce paylaşılır ve maliyeti o karedeki ROI’lere paylaştırılır."),
        ("Referans zincirleri", "Çapalar, ana deneydeki yalın ZXing-C++ ve AdaptLIME-QR uygulamalarını yeniden çalıştırır. CLAHE kolu özgün okumadan sonra yalnızca CLAHE’yi dener. Loşta LIME kolu özgün okuma başarısızsa CLAHE olmadan loşluk denetimine geçer."
         if args.anchored_ablation else "Pyzbar V2 + Retinex’in tarihsel bölge okuması ve perspektif yedeği korundu. Referans LIME zincirleri her ışıkta, Retinex zincirleri yalnızca loşluk koşulunda çalıştı."),
        ("Kapsanan CPU", "Çıkarılmış ROI başına ön işleme ve çözme iş parçacığı süresi. Video alımı, tam karede QR tespiti, ROI çıkarımı, model yükleme, beklenen bayta göre puanlama ve dosya yazma kapsam dışı."),
        ("Tekrarlar", "Ortalama ve örnek standart sapma tam tekrarların CPU/duvar toplamları üzerinden hesaplandı. Ortak medyan ve P95 tüm tam tekrarlardaki tekil ROI sürelerinden hesaplandı. Kare süreleri aynı kaynak karesindeki uygun ROI sürelerinin toplamıdır."),
        ("Doğruluk", "Baskı geçişi, tam görünür ROI’lerden en az birinde beklenen baytlar okunduğunda başarılı sayılır. İlk okuma gecikmesi başarılı geçişler için ilk tam görünür kareden itibaren nominal 30 FPS video zamanıdır. Genel tabloda fiziksel geçişlerin tekrar sayısıyla çoğaltılmasını önlemek için ilk tam tekrarın dağılımı verildi."),
        ("Donanım",f"{meta['cpu_model']} | 1 çalışan | mantıksal CPU {meta['cpu']}"),
        ("Yazılım",json.dumps(meta["environment"],ensure_ascii=False)),
        ("Komut",meta["command"]),
        ("Sağlama değerleri",json.dumps(meta["sha256"],ensure_ascii=False)),
    ):
        notes.append(row)
    n = len(repetitions)
    if args.anchored_ablation:
        anchor_sheets(book, meta, methods, repetitions, repeat_rows)
        ablation_sheet(book, args.checkpoints / f"repeat-{repetitions[0]:02}", meta, methods, repeat_rows, repetitions)
    method_count = len(methods)
    for ws, header, count in ((summary,SUMMARY_HEADER,2*method_count),(repeat_sheet,REPEAT_HEADER,2*n*method_count),
                              (video_sheet,video_header,72*n*method_count),(pass_sheet,pass_header,360*n*method_count),
                              (validation,validation_header,method_count),(pair_sheet,pair_header,4*(method_count-1))):
        filter_sheet(ws,len(header),count)
    temp = args.output.with_suffix(".tmp.xlsx")
    book.save(temp)
    check = load_workbook(temp,read_only=True,data_only=True)
    try:
        if (sum(1 for _ in check["Genel Karşılaştırma"].values) != 2*method_count+1
                or sum(1 for _ in check["Tekrarlar"].values) != 2*method_count*n+1):
            raise ValueError("Incomplete summary sheets.")
        if sum(1 for _ in check["Baskı Geçişleri"].values) != 360*n*method_count+1:
            raise ValueError("Missing detailed pass records.")
    finally:
        check.close()
    temp.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--payloads", type=Path, help="Location of the original reference payloads on this machine.")
    parser.add_argument("--anchored-ablation", action="store_true", help="Read the four-method ZXing ablation checkpoints.")
    parser.add_argument("--allow-partial", action="store_true", help="Export only whole completed repetitions.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new workbook path.")
    export(args)


if __name__ == "__main__":
    main()
