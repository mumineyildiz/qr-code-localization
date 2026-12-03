"""Independent readback of the completed artifact."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile
from openpyxl import load_workbook
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_folder", type=Path)
    parser.add_argument("--opencv-reference", type=Path)
    args = parser.parse_args()
    root = args.result_folder
    env = json.loads((root / 'environment.json').read_text())
    old = load_workbook(env['historical'], read_only=True, data_only=True)
    it = old['Baskı Kareleri'].values
    names = next(it)
    previous = {tuple(row[:3]): row for row in it}
    old.close()
    original_labels = {
        "v2": "Pyzbar V2",
        "clahe": "V2 + bölge CLAHE",
        "adaptive": "V2 + adaptif Retinex",
        "proposed": "V2 → CLAHE → loşta Retinex",
    }
    indices = {key: [names.index(f"{method} / {flag}") for flag in ("doğru", "yanlış içerik", "Retinex")]
               for key, method in original_labels.items()}
    old_opencv = {}
    archived_cv = args.opencv_reference
    if archived_cv is not None:
        for ref, series in json.loads(archived_cv.read_text()):
            for item in series:
                old_opencv[ref[5], ref[3], item[0]] = tuple(item[2][:2])
    summary = json.loads((root / "ozet_ve_dogrulama.json").read_text())
    raw_counts = defaultdict(Counter)
    raw_passages = defaultdict(set)
    raw_times = defaultdict(list)
    actual_roi, sources, difficult = 0, 0, 0
    decoder_differences = []
    opencv_differences = []
    known_labels = {
        "v2": "Pyzbar V2", "clahe": "V2 + CLAHE", "adaptive": "V2 + adaptif Retinex",
        "proposed": "Önerilen V2 → CLAHE → loşta Retinex", "proposed_rescaled": "Önerilen, ölçeklenmiş Retinex",
        "opencv": "OpenCV V2", "zxing": "ZXing-C++", "wechat": "WeChatQRCode",
    }
    for path in sorted((root / "video_records").glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            video = json.load(handle)
        sources += video["video_frames"]
        for passage in video['passages']:
            passage_key = video["video"], passage["print_order"]
            for case in passage['frames']:
                actual_roi += 1
                difficult += case["hard"]
                key = (*passage_key, case["frame"])
                oldcase = previous.pop(key)
                for method, index in indices.items():
                    got = case["methods"][method]
                    wanted = tuple(bool(oldcase[i]) for i in index)
                    new = got[0], got[1], got[3]
                    if wanted != new:
                        decoder_differences.append((key, method, wanted, new))
                if old_opencv and old_opencv.get(key) != tuple(case['methods']['opencv'][:2]):
                    opencv_differences.append(key)
                for method, (correct, wrong, (cpu, wall), triggered, symbols) in case["methods"].items():
                    counts = raw_counts[method]
                    counts["roi"] += 1
                    counts["correct"] += correct
                    counts["wrong"] += wrong
                    counts["triggers"] += triggered
                    assert cpu >= 0 and wall >= cpu - 3000
                    payloads = [bytes.fromhex(payload) for payload, _, in_roi in symbols if in_roi]
                    expected = bytes.fromhex(passage["expected_hex"])
                    assert correct == (expected in payloads) and wrong == any(value != expected for value in payloads)
                    if correct:
                        raw_passages[method].add(passage_key)
                    raw_times[method].append(cpu / 1e6)
                if case['hard']:
                    assert len(case['arms'])==4 and case['fixed_quad']
                for name, (med, p90, scene, roi) in env["threshold_settings"].items():
                    measure = case["scene"][str(scene)][0]
                    scene_dark = measure[0] <= med and measure[1] <= p90
                    allowed = case["foreground_empty"] and scene_dark
                    if allowed:
                        measured = case["roi_metrics"][str(roi)][0]
                        allowed = measured[0] <= med and measured[1] <= p90
                    assert allowed == case["gates"][name], (key, name)
    assert not previous and actual_roi==22801 and sources==17752
    assert len(env['files'])==72 and not env['missing']
    assert len(decoder_differences)==sum(v['count'] for v in summary['validation']['original_differences'].values())
    assert difficult==raw_counts['proposed']['triggers']==raw_counts['proposed_rescaled']['triggers']
    for method, count in raw_counts.items():
        family='Retinex ölçekleme' if method=='proposed_rescaled' else 'Çözücü karşılaştırması'
        row=next(x for x in summary['summary'] if x['Aile']==family and x['Grup']=='Tümü' and x['Yöntem']==known_labels[method])
        assert (count['roi'],count['correct'],count['wrong'],count['triggers'],len(raw_passages[method])) == (
            row['ROI sayısı'],row['Doğru kare'],row['Yanlış içerikli kare'],row['Retinex tetikleme'],row['Doğru geçiş'])
        assert isclose(float(np.percentile(raw_times[method],95)),row['ROI CPU P95 (ms)'],rel_tol=1e-10)
        print(known_labels[method],len(raw_passages[method]),dict(count))
    trace_counts=Counter()
    with gzip.open(root/'roi_iz.csv.gz','rt',encoding='utf-8-sig',newline='') as h:
        for row in csv.DictReader(h):
            trace_counts[row['family'],row['method']] += 1
    assert trace_counts['Çözücü karşılaştırması','zxing']==22801
    assert trace_counts['Çözücü karşılaştırması','wechat']==22801
    assert trace_counts['Zor ROI','gray_direct']==difficult
    with ZipFile(root/'QR_major_revizyon_sonuclari.xlsx') as wb:
        assert wb.testzip() is None
    print('Original ROI keys',actual_roi,'difficult',difficult,'source frames',sources,
          'historical primary diffs',len(decoder_differences),'historical OpenCV diffs',len(opencv_differences),
          'flattened trace rows',sum(trace_counts.values()))
    print('First OpenCV difference',opencv_differences[:1])


if __name__ == "__main__":
    main()
